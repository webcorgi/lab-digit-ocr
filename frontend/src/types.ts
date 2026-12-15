export type RecognitionMode = "table" | "digits_only" | "single_sequence" | "grid";
export type RotationOption = "auto" | "0" | "90" | "180" | "270";
export type CellType = "header" | "metadata" | "number" | "text" | "date" | "empty";

export interface HealthResponse {
  status: "ok" | "models_missing";
  detector_loaded: boolean;
  detector_mode: "yolo11_onnx" | "adaptive_table" | "grid_fallback";
  recognizer_loaded: boolean;
  recognizer_architecture: string | null;
  doc_ori_loaded?: boolean;
  text_det_loaded?: boolean;
  korean_ocr_loaded?: boolean;
  allowed_chars: string;
  confidence_threshold: number;
  active_learning_samples: number;
  retrain_recommended: boolean;
}

export interface CellResult {
  cell_id: string;
  row: number;
  col: number;
  row_span: number;
  col_span: number;
  cell_type: CellType;
  bbox: [number, number, number, number];
  text: string;
  numeric_value: number | null;
  confidence: number;
  char_confidences: number[];
  needs_review: boolean;
  review_reason: string | null;
  crop_base64: string | null;
  edited: boolean;
  confirmed?: boolean;
  original_text: string | null;
  is_ditto?: boolean;
  is_manual?: boolean;
  trainable?: boolean;
  exclude_from_training?: boolean;
}

export interface RecognitionResponse {
  image_width: number;
  image_height: number;
  rows: number;
  cols: number;
  detector_used: "yolo11_onnx" | "adaptive_table" | "text_det_grid" | "grid_fallback" | "single_sequence";
  recognizer_architecture: string;
  mode_used: string;
  applied_rotation: number;
  deskew_angle: number;
  metadata_lines: string[];
  detected_date: string | null;
  sheet_title_suggestion: string | null;
  upright_image_base64: string | null;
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

export interface ActiveLearningStats {
  total_count: number;
  pending_count: number;
  trained_count: number;
  last_feedback_at: string | null;
  last_run: {
    id: number;
    triggered_at: string;
    pending_count: number;
    status: string;
    details: string | null;
  } | null;
  schedule_kst: string;
}

export interface CloudFeedbackResponse extends ActiveLearningStats {
  saved_count: number;
  rejected_count: number;
}
