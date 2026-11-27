package config

const (
	PackageID            = "cloud.lazycat.aipod.nemotron-labs-image-30b-a3b"
	Version              = "0.1.0"
	PublicServiceName    = "Nemotron-Labs-Image-30B-A3B"
	PublicModelID        = "Nemotron-Labs-Image-30B-A3B"
	DefaultServiceName   = "nemotron-labs-image-30b-a3b"
	DefaultAPIPort       = 18490
	DefaultAPIKey        = "local"
	DefaultPort          = 8080
	DefaultBackend       = "http://host.lzcapp:40794"
	DeviceModelNamespace = "nemotron-labs-image-30b-a3b/models"
	ArtifactNamespace    = "cloud.lazycat.aipod.nemotron-labs-image-30b-a3b/models"
	NetworkDriveDisplay  = "/AI 模型/Nemotron-Labs-Image-30B-A3B/"

	TargetThor    = "thor"
	TargetOrinJP7 = "orin-jp7"
	TargetOrinJP6 = "orin-jp6"

	EngineVLLM = "vllm"

	DefaultContextLength = 6144
	MinContextLength     = 4096
	MaxContextLength     = 8192
	ContextLengthStep    = 1024
	MaxConcurrency       = 1
	DefaultModelProvider = "modelscope"

	// Upstream source identity pinned to immutable commit.
	UpstreamRepository = "nvidia/Nemotron-Labs-Image-30B-A3B"
	UpstreamRevision   = "d7c2ba6a59a384080f0bdd5b1e846da03804cdd1"
	UpstreamLicense    = "NVIDIA License"
)
