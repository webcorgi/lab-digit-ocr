export type RecognitionMode = "table" | "grid" | "single_sequence";

export interface HealthResponse {
  status: "ok" | "models_missing";
  detector_loaded: boolean;
  detector_mode: "yolo11_onnx" | "grid_fallback";
  recognizer_loaded: boolean;
  recognizer_architecture: string | null;
  allowed_chars: string;
  confidence_threshold: number;
  active_learning_samples: number;
  retrain_recommended: boolean;
}

export interface CellResult {
  cell_id: string;
  row: number;
  col: number;
  bbox: [number, number, number, number];
  text: string;
  numeric_value: number | null;
  confidence: number;
  char_confidences: number[];
  needs_review: boolean;
  review_reason: string | null;
  crop_base64: string | null;
  edited: boolean;
  original_text: string | null;
}

export interface RecognitionResponse {
  image_width: number;
  image_height: number;
  rows: number;
  cols: number;
  detector_used: "yolo11_onnx" | "grid_fallback" | "single_sequence";
  recognizer_architecture: string;
  confidence_threshold: number;
  total_cells: number;
  low_confidence_count: number;
  average_confidence: number;
  inference_ms: number;
  cells: CellResult[];
}

export interface FeedbackBatchResponse {
  saved_count: number;
  rejected_count: number;
  total_accumulated: number;
  retrain_min_samples: number;
  retrain_target_samples: number;
  retrain_recommended: boolean;
}
