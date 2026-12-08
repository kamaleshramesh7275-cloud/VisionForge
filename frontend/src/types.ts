export interface HealthInfo {
  status: string;
  tesseract_available: boolean;
  families: string[];
  font_families: string[];
  palettes: string[];
  models_count: number;
  ready_models_count: number;
  runs_count: number;
}

export interface RunInfo {
  run_id: string;
  run_dir: string;
  eval_report_path: string | null;
  dataset_path: string | null;
  diversity_path: string | null;
  spot_check_path: string | null;
  models: string[];
  sample_count: number;
  updated_at: string;
}

export interface ModelEntry {
  spec: string;
  provider: string;
  display_name: string;
  status: string;
  is_real: boolean;
  base_url: string | null;
  api_key_env: string | null;
}

export interface PingResult {
  spec: string;
  provider: string;
  online: boolean;
  detail: string;
  latency_ms: number;
}

export interface SweepJob {
  run_name: string;
  status: "running" | "completed" | "failed";
  percent: number;
  stage: string;
  completed_models: string[];
  total_models: number;
  error?: string | null;
}

export interface GeneratedTask {
  sample_id: string;
  spec: Record<string, any>;
  verification: {
    passed: boolean;
    ambiguity_passed: boolean;
    svg_answer: string | null;
    cv_ocr_answer: string | null;
    rejection_reason: string | null;
    measurements: Record<string, any>;
  };
  png_sha256: string;
  svg_sha256: string;
  png_base64: string;
  svg_text: string;
}

export interface ProbeResult {
  model: string;
  is_real?: boolean;
  predicted: string;
  gold: string;
  passed: boolean;
  latency_ms: number;
  raw_output: string;
  error?: string | null;
}

export interface KeyStatusMap {
  [key: string]: {
    configured: boolean;
    masked: string;
    is_url: boolean;
  };
}
