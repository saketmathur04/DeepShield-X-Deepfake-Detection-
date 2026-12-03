export interface ExperimentMetrics {
  accuracy?: number;
  balancedAccuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  sensitivity?: number;
  specificity?: number;
  mcc?: number;
  rocAuc?: number;
  prAuc?: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  architecture: string;
  family: string;
  parameters: string;
  total_parameters?: number;
  pretrained: boolean;
  metrics: Record<string, number | null>;
  checkpoint_size_mb?: number;
  cpu_latency_ms?: number;
  latency_std_ms?: number;
  throughput_fps?: number;
  inference_available?: boolean;
}

export interface Experiment {
  id: string;
  name: string;
  model: string;
  dataset: string;
  status: "Completed" | "Not Run" | "Failed";
  metrics?: ExperimentMetrics;
  config?: Record<string, unknown>;
  confusion?: { tn: number; fp: number; fn: number; tp: number } | null;
}

export interface MasterBenchmarkItem {
  model_id: string;
  display_name: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  sensitivity: number;
  specificity: number;
  balanced_accuracy: number;
  mcc: number;
  cohen_kappa: number;
  npv: number;
  fpr: number;
  fnr: number;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
}

export interface StatisticalMetricCI {
  mean: number;
  std: number;
  ci_lower: number;
  ci_upper: number;
}

export interface StatisticalItem {
  model: string;
  iterations: number;
  accuracy: StatisticalMetricCI;
  f1: StatisticalMetricCI;
  roc_auc: StatisticalMetricCI;
  pr_auc: StatisticalMetricCI;
}

export interface SystemInfo {
  status: string;
  framework: string;
  device: string;
  device_name: string;
  cuda_available: boolean;
  models_count: number;
  models_available: string[];
  benchmark_dataset: string;
  test_samples: number;
  test_protocol: string;
}

export interface ResearchPlot {
  id: string;
  title: string;
  filename: string;
  category: string;
  description: string;
  url: string;
  size_bytes?: number;
}

export interface DetectionResult {
  prediction: "REAL" | "FAKE";
  probability: number;
  confidence: number;
  model: string;
  threshold: number;
  inferenceTime: number;
  demo: false;
  original_image?: string;
  face_crop_image?: string;
  face_detected?: boolean;
  face_box?: number[] | null;
  heatmap_image?: string;
  overlay_image?: string;
  attribution?: string;
  scene_probability?: number;
  face_probability?: number | null;
}

export interface VideoTimelinePoint {
  frame: number;
  timestamp: number;
  probability: number;
  prediction: "REAL" | "FAKE";
  face_detected?: boolean;
  /** Score from the face crop before core corroboration. */
  face_probability?: number | null;
  /** Score from the landmark-derived facial core, when available. */
  core_probability?: number | null;
}

export interface VideoDetectionResult extends DetectionResult {
  framesAnalyzed: number;
  facesDetectedInFrames?: number;
  coreFramesEvaluated?: number;
  previewImage?: string;
  timeline?: VideoTimelinePoint[];
  p90_probability?: number;
  max_probability?: number;
  sustained_ratio?: number;
  anomaly_type?: string;
  forensic_video_url?: string;
  forensic_video_id?: string;
  metadata: {
    frameCount: number;
    fps: number;
    width: number;
    height: number;
    durationSeconds?: number | null;
  };
}

export interface ErrorAnalysisData {
  experiment_id: string;
  total_samples: number;
  total_errors: number;
  false_positives: number;
  false_negatives: number;
  true_positives: number;
  true_negatives: number;
  error_rate: number;
  confusion_matrix: {
    tp: number;
    tn: number;
    fp: number;
    fn: number;
  };
}

export interface RobustnessItem {
  perturbation_id: string;
  perturbation_name: string;
  detection_rate_recall: number;
  performance_retention_pct: number;
  evaluated_samples: number;
}

export interface ManipulationItem {
  manipulation: string;
  accuracy: number;
  f1: number;
  sample_count: number;
}

export interface ReportItem {
  id: string;
  name: string;
  experiment: string;
  status: string;
  has_results: boolean;
}

const configuredBase = import.meta.env["VITE_API_BASE_URL"] as string | undefined;

export function getApiBase(): string {
  if (configuredBase) return configuredBase.replace(/\/$/, "");
  if (typeof window !== "undefined") {
    const host = window.location.hostname || "127.0.0.1";
    return `http://${host}:8000/api`;
  }
  return "http://127.0.0.1:8000/api";
}

export function getBackendBase(): string {
  if (configuredBase) {
    const clean = configuredBase.replace(/\/$/, "");
    if (clean === "/api") return "";
    return clean.endsWith("/api") ? clean.slice(0, -4) : clean;
  }
  if (typeof window !== "undefined") {
    const host = window.location.hostname || "127.0.0.1";
    return `http://${host}:8000`;
  }
  return "http://127.0.0.1:8000";
}

export const API_BASE = "http://127.0.0.1:8000/api";
export const BACKEND_URL = "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const base = getApiBase();
  const alternateBase = base.includes("localhost")
    ? base.replace("localhost", "127.0.0.1")
    : base.replace("127.0.0.1", "localhost");

  let response: Response;
  try {
    response = await fetch(`${base}${path}`, init);
  } catch (primaryErr) {
    try {
      response = await fetch(`${alternateBase}${path}`, init);
    } catch {
      throw primaryErr;
    }
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      message = data.detail || message;
    } catch {
      // Keep status code message
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

function mediaForm(file: File, model: string, threshold: number, maxFrames?: number) {
  const form = new FormData();
  form.append("file", file);
  form.append("model", model);
  form.append("threshold", String(threshold));
  if (maxFrames != null) {
    form.append("max_frames", String(maxFrames));
  }
  return form;
}

export const formatPercent = (value?: number | null) =>
  value == null ? "—" : `${(value * 100).toFixed(2)}%`;

export const formatMetric = (value?: number | null, digits: number = 4) =>
  value == null ? "—" : value.toFixed(digits);

export const getPlotImageUrl = (url: string) => {
  if (url.startsWith("http://") || url.startsWith("https://")) {
    return url;
  }
  const base = getBackendBase();
  return `${base}${url.startsWith("/") ? "" : "/"}${url}`;
};

export const getMediaUrl = (url?: string | null) => {
  if (!url) return "";
  if (url.startsWith("http://") || url.startsWith("https://")) {
    return url;
  }
  const base = getBackendBase();
  return `${base}${url.startsWith("/") ? "" : "/"}${url}`;
};

export const deepshieldApi = {
  health: () => request<{ status: string; engine: string; version: string }>("/health"),
  systemInfo: () => request<SystemInfo>("/analysis/system-info"),
  listModels: () => request<ModelInfo[]>("/models"),
  listExperiments: () => request<Experiment[]>("/experiments"),
  getExperiment: (id: string) => request<Experiment>(`/experiments/${encodeURIComponent(id)}`),
  getComparison: () =>
    request<Array<{ id: string; name: string; architecture: string; pretrained: boolean; metrics: ExperimentMetrics }>>(
      "/analysis/comparison"
    ),
  getMasterBenchmark: () => request<MasterBenchmarkItem[]>("/analysis/master-benchmark"),
  getStatistical: () => request<StatisticalItem[]>("/analysis/statistical"),
  getResearchPlots: () => request<ResearchPlot[]>("/analysis/research-plots"),
  getRobustness: () => request<RobustnessItem[]>("/analysis/robustness"),
  getManipulation: () => request<ManipulationItem[]>("/analysis/manipulation"),
  getErrors: (id: string) => request<ErrorAnalysisData>(`/analysis/errors/${encodeURIComponent(id)}`),
  getReports: () => request<ReportItem[]>("/reports"),
  predictImage: (file: File, model: string, threshold: number) =>
    request<DetectionResult>("/predict", {
      method: "POST",
      body: mediaForm(file, model, threshold),
    }),
  gradcam: (file: File, model: string) =>
    request<Pick<DetectionResult, "original_image" | "heatmap_image" | "overlay_image">>("/gradcam", {
      method: "POST",
      body: mediaForm(file, model, 0.5),
    }),
  predictVideo: (file: File, model: string, threshold: number, maxFrames: number) =>
    request<VideoDetectionResult>("/predict-video", {
      method: "POST",
      body: mediaForm(file, model, threshold, maxFrames),
    }),
};
