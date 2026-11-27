package lpk

import (
	"testing"

	"nemotron-labs-image-deployer/internal/config"
)

func TestClassifyDeviceTarget(t *testing.T) {
	tests := []struct {
		name    string
		dev     HostDevice
		want    string
		wantErr bool
	}{
		{
			name: "Thor T5000 L4T 39.2",
			dev:  HostDevice{Model: "AGX Thor T5000", L4TVersion: "39.2.0"},
			want: config.TargetThor,
		},
		{
			name: "Thor L4T 38.4",
			dev:  HostDevice{Model: "Thor Dev", L4TVersion: "38.4.0"},
			want: config.TargetThor,
		},
		{
			name: "Orin 64GB JP7 L4T 39.2.1",
			dev:  HostDevice{Model: "AGX Orin 64GB", L4TVersion: "39.2.1"},
			want: config.TargetOrinJP7,
		},
		{
			name: "Orin 64GB JP6 L4T 36.4.3",
			dev:  HostDevice{Model: "AGX Orin 64GB", L4TVersion: "36.4.3"},
			want: config.TargetOrinJP6,
		},
		{
			name:    "Unsupported Orin NX",
			dev:     HostDevice{Model: "Orin NX 16GB", L4TVersion: "36.4.3"},
			wantErr: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ClassifyDeviceTarget(tc.dev)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %q", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}
