package lpk

import "errors"

const piAgentConfigTarget = "~/.pi/agent/models.json"

func BuildPiAgentConfig(record DeploymentRecord) map[string]any {
	return map[string]any{}
}

func (s *Server) persistPiAgentConfig(_ DeploymentRecord) error {
	return nil
}

func (s *Server) deletePiAgentConfig(_ string) error {
	return nil
}

func errPiAgentUnsupported() error {
	return errors.New("图像生成模型不适用 Pi Agent 聊天配置")
}
