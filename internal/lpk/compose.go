package lpk

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"nemotron-labs-image-deployer/internal/config"
)

func BuildCacheDirectoryName(target string, rt RuntimeTargetManifest, matchedCache *RuntimeCacheEntry, settings deploymentSettings) string {
	if matchedCache != nil && validSHA256Hex(matchedCache.Fingerprint) {
		return strings.ToLower(matchedCache.Fingerprint)
	}
	idPrefix := "unpinned"
	if len(rt.RuntimeImageSHA256) >= 12 {
		idPrefix = strings.ToLower(rt.RuntimeImageSHA256[:12])
	} else if len(rt.SHA256) >= 12 {
		idPrefix = strings.ToLower(rt.SHA256[:12])
	}
	return fmt.Sprintf("cold-%s-%s-%d-%d", target, idPrefix, settings.ContextLength, settings.Concurrency)
}

func BuildInferenceCompose(target string, rt RuntimeTargetManifest, groups []ModelGroupEntry, modelRoot, cacheDir string, settings deploymentSettings, budget MemoryBudget) ([]byte, error) {
	modelRoot = strings.TrimSpace(modelRoot)
	if modelRoot == "" || modelRoot == "/" || !filepath.IsAbs(modelRoot) || strings.ContainsAny(modelRoot, "\r\n\x00:") {
		return nil, errors.New("算力舱模型存储根目录无效")
	}
	cacheDir = strings.TrimSpace(cacheDir)
	if cacheDir == "" || cacheDir == "." || cacheDir == ".." || filepath.Base(cacheDir) != cacheDir || strings.ContainsAny(cacheDir, "\\/\r\n\x00:") {
		return nil, errors.New("运行缓存目录名称无效")
	}
	if strings.TrimSpace(rt.Image) == "" {
		return nil, fmt.Errorf("目标 %s 缺少运行镜像名称", target)
	}
	if err := validateContextLengthValue(settings.ContextLength); err != nil {
		return nil, err
	}

	lp := rt.LaunchProfile
	maxBatched := lp.MaxNumBatchedTokens
	if maxBatched <= 0 {
		maxBatched = 4096
	}
	maxSeqs := lp.MaxNumSeqs
	if maxSeqs <= 0 {
		maxSeqs = config.MaxConcurrency
	}
	gpuUtil := budget.GPUMemoryUtilization
	if gpuUtil <= 0.1 || gpuUtil > 0.95 {
		gpuUtil = 0.78
	}

	args := []string{"python3", "/runtime/server.py"}

	var out strings.Builder
	out.WriteString("services:\n")
	fmt.Fprintf(&out, "  %s:\n", config.DefaultServiceName)
	fmt.Fprintf(&out, "    image: %s\n", rt.Image)
	out.WriteString("    pull_policy: never\n")
	out.WriteString("    restart: unless-stopped\n")
	out.WriteString("    network_mode: host\n")
	out.WriteString("    init: true\n")
	out.WriteString("    gpus: all\n")
	out.WriteString("    ipc: host\n")
	out.WriteString("    shm_size: 8gb\n")
	out.WriteString("    ulimits:\n      memlock: -1\n      stack: 67108864\n")

	cmdJSON, _ := json.Marshal(args)
	fmt.Fprintf(&out, "    entrypoint: %s\n", cmdJSON)

	out.WriteString("    volumes:\n")
	decoderDir := "/model/Nemotron-Labs-Image-Tokenizer"
	for _, g := range groups {
		targetPath := g.MountTarget
		if targetPath == "" {
			targetPath = "/" + g.Role
		}
		if g.Role == "tokenizer" {
			decoderDir = targetPath
		}
		mountSpec, _ := json.Marshal(filepath.Join(modelRoot, g.Role) + ":" + targetPath + ":ro")
		fmt.Fprintf(&out, "      - %s\n", mountSpec)
	}
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/cache:/root/.cache\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/triton:/root/.triton\n", cacheDir)
	fmt.Fprintf(&out, "      - ${LZC_AGENT_CACHE_DIR}/%s/nv:/root/.nv\n", cacheDir)
	if lp.MountHostPtxas {
		out.WriteString("      - /usr/local/cuda/bin/ptxas:/usr/local/cuda/bin/ptxas:ro\n")
	}

	out.WriteString("    environment:\n")
	fmt.Fprintf(&out, "      AIPOD_METRICS_PORT: %q\n", strconv.Itoa(config.DefaultAPIPort))
	fmt.Fprintf(&out, "      PORT: %q\n", strconv.Itoa(config.DefaultAPIPort))
	fmt.Fprintf(&out, "      NEMOTRON_IMAGE_MODEL_ID: %q\n", config.PublicModelID)
	out.WriteString("      NEMOTRON_IMAGE_MODEL_DIR: \"/model\"\n")
	fmt.Fprintf(&out, "      NEMOTRON_IMAGE_DECODER_DIR: %q\n", decoderDir)
	fmt.Fprintf(&out, "      NEMOTRON_MAX_MODEL_LEN: %q\n", strconv.Itoa(settings.ContextLength))
	fmt.Fprintf(&out, "      NEMOTRON_MAX_NUM_SEQS: %q\n", strconv.Itoa(maxSeqs))
	fmt.Fprintf(&out, "      NEMOTRON_MAX_NUM_BATCHED_TOKENS: %q\n", strconv.Itoa(maxBatched))
	fmt.Fprintf(&out, "      NEMOTRON_GPU_MEM_UTIL: %q\n", fmt.Sprintf("%.2f", gpuUtil))
	if lp.EnforceEager {
		out.WriteString("      NEMOTRON_ENFORCE_EAGER: \"1\"\n")
	} else {
		out.WriteString("      NEMOTRON_ENFORCE_EAGER: \"0\"\n")
	}
	if lp.Quantization != "" {
		fmt.Fprintf(&out, "      NEMOTRON_QUANTIZATION: %q\n", lp.Quantization)
	}
	if lp.KVCacheDtype != "" && lp.KVCacheDtype != "auto" {
		fmt.Fprintf(&out, "      NEMOTRON_KV_CACHE_DTYPE: %q\n", lp.KVCacheDtype)
	}
	if lp.MambaSSMCacheDtype != "" {
		fmt.Fprintf(&out, "      NEMOTRON_MAMBA_SSM_CACHE_DTYPE: %q\n", lp.MambaSSMCacheDtype)
	}
	out.WriteString("      HF_HUB_OFFLINE: \"1\"\n")
	out.WriteString("      TRANSFORMERS_OFFLINE: \"1\"\n")
	out.WriteString("      TRITON_CACHE_DIR: /root/.triton\n")
	out.WriteString("      CUDA_CACHE_PATH: /root/.nv\n")
	out.WriteString("      VLLM_NO_USAGE_STATS: \"1\"\n")
	out.WriteString("      VLLM_WORKER_MULTIPROC_METHOD: \"spawn\"\n")
	if lp.MountHostPtxas {
		out.WriteString("      TRITON_PTXAS_PATH: /usr/local/cuda/bin/ptxas\n")
		out.WriteString("      TRITON_PTXAS_BLACKWELL_PATH: /usr/local/cuda/bin/ptxas\n")
	}
	if len(lp.ExtraEnv) > 0 {
		keys := make([]string, 0, len(lp.ExtraEnv))
		for k := range lp.ExtraEnv {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&out, "      %s: %q\n", k, lp.ExtraEnv[k])
		}
	}

	hcScript := fmt.Sprintf(
		"import json,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:%d/ready',timeout=5); assert r.status==200; d=json.load(urllib.request.urlopen('http://127.0.0.1:%d/v1/models',timeout=5)); assert any(m.get('id')=='%s' for m in d.get('data',[]))",
		config.DefaultAPIPort, config.DefaultAPIPort, config.PublicModelID,
	)
	hcArgs := []string{"CMD", "python3", "-I", "-S", "-c", hcScript}
	hcJSON, _ := json.Marshal(hcArgs)
	fmt.Fprintf(&out, "    healthcheck:\n      test: %s\n      interval: 10s\n      timeout: 10s\n      retries: 18\n      start_period: 60m\n", hcJSON)

	return []byte(out.String()), nil
}
