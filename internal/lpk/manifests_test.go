package lpk

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"nemotron-labs-image-deployer/internal/config"
)

func newTestServer(t *testing.T, handler http.Handler) *Server {
	t.Helper()
	ts := httptest.NewServer(handler)
	t.Cleanup(ts.Close)
	srv, err := NewServer(ts.URL, t.TempDir())
	if err != nil {
		t.Fatalf("NewServer failed: %v", err)
	}
	t.Cleanup(srv.Close)
	return srv
}

func TestDualSourceAllowlist(t *testing.T) {
	for _, bad := range []struct{ url, provider string }{
		{"https://registry-static.lazycat.cloud/docker/registry/v2/blobs/sha256/ab/abcd/data", "modelscope"},
		{"https://registry.lazycat.cloud/test.tar", "huggingface"},
		{"http://huggingface.co/a/b/resolve/commit/f", "huggingface"},
		{"https://huggingface.co/a/b/resolve/commit/f", "modelscope"},
		{"https://modelscope.cn/models/a/b/resolve/commit/f", "huggingface"},
	} {
		if err := ValidateAllowedSourceURL(bad.url, bad.provider); err == nil {
			t.Fatalf("expected error for %s (%s)", bad.url, bad.provider)
		}
	}

	for _, good := range []struct{ url, provider string }{
		{"https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B/resolve/" + strings.Repeat("a", 40) + "/model.safetensors", "huggingface"},
		{"https://modelscope.cn/models/manateelazycat/Nemotron-Labs-Image-30B-A3B/resolve/" + strings.Repeat("b", 40) + "/model.safetensors", "modelscope"},
	} {
		if err := ValidateAllowedSourceURL(good.url, good.provider); err != nil {
			t.Fatalf("expected valid URL %s, got err: %v", good.url, err)
		}
	}
}

func TestDualImageIDPreflight(t *testing.T) {
	ociID := "sha256:" + strings.Repeat("1", 64)
	cfgID := "sha256:" + strings.Repeat("2", 64)

	srv := newTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/model-host/v1/devices/sn-1/images/status" {
			var req ImageStatusRequest
			_ = json.NewDecoder(r.Body).Decode(&req)
			if req.ImageID == cfgID {
				writeJSON(w, http.StatusOK, ImageStatusResponse{Image: req.Image, ImageID: cfgID, Ready: true})
				return
			}
			writeJSON(w, http.StatusOK, ImageStatusResponse{Image: req.Image, Ready: false})
			return
		}
		writeJSON(w, http.StatusNotFound, map[string]string{"error": "not found"})
	}))

	rt := RuntimeTargetManifest{
		Target:        config.TargetThor,
		Image:         "local/nemotron-labs-image-30b-a3b-thor:0.1.0",
		ImageID:       ociID,
		ConfigImageID: cfgID,
	}
	ready, matched, err := srv.deviceRuntimeImageReady(t.Context(), "sn-1", "u1", rt)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !ready || matched != cfgID {
		t.Fatalf("expected match on configImageId %s, got ready=%v matched=%q", cfgID, ready, matched)
	}
}

func TestThorComposeGenerationAndSanitization(t *testing.T) {
	groups := []ModelGroupEntry{{Role: "model", MountTarget: "/model"}}
	settings := deploymentSettings{ContextLength: config.DefaultContextLength, Concurrency: config.MaxConcurrency, ModelProvider: "modelscope"}

	vllmRT := RuntimeTargetManifest{
		Target:             config.TargetThor,
		Image:              "local/nemotron-labs-image-30b-a3b-thor:0.1.0",
		RuntimeImageSHA256: strings.Repeat("a", 64),
		LaunchProfile: RuntimeLaunchProfile{
			Engine:              config.EngineVLLM,
			KVCacheDtype:        "auto",
			MambaSSMCacheDtype:  "bfloat16",
			MaxNumSeqs:          1,
			MaxNumBatchedTokens: 4096,
			MountHostPtxas:      true,
		},
	}
	budget := ComputeMemoryBudget(config.TargetThor, 122<<30, config.DefaultContextLength, nil)
	composeBytes, err := BuildInferenceCompose(config.TargetThor, vllmRT, groups, "/ssd/lzc-ai-agent/models/nemotron-image", "cache-thor", settings, budget)
	if err != nil {
		t.Fatalf("BuildInferenceCompose error: %v", err)
	}
	cs := string(composeBytes)
	for _, want := range []string{
		"pull_policy: never",
		"/runtime/server.py",
		"/model:ro",
		"AIPOD_METRICS_PORT",
		"NEMOTRON_IMAGE_MODEL_ID",
		"NEMOTRON_MAMBA_SSM_CACHE_DTYPE",
	} {
		if !strings.Contains(cs, want) {
			t.Fatalf("compose missing %q:\n%s", want, cs)
		}
	}

	san := SanitizePublicText("failed running local/nemotron-labs-image-30b-a3b-thor:0.1.0 at /ssd/lzc-ai-agent/models/x --gpu-memory-utilization 0.78")
	if strings.Contains(san, "local/") || strings.Contains(san, "/ssd/lzc-ai-agent") || strings.Contains(san, "--gpu-memory-utilization") {
		t.Fatalf("sanitization leaked internal details: %q", san)
	}
}
