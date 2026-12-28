/**
 * Frontend API service module for communicating with the AI Image Detector backend.
 */

const getBaseUrl = (): string => {
  // 1. Explicit Vite environment variable takes top priority (e.g. Cloudflare Pages build)
  const viteApiUrl =
    typeof import.meta !== "undefined" && import.meta.env
      ? (import.meta.env.VITE_API_URL as string | undefined)?.trim()
      : undefined;
  if (viteApiUrl) {
    return viteApiUrl.replace(/\/+$/, "");
  }

  // 2. Development mode defaults to local FastAPI server
  if (typeof import.meta !== "undefined" && import.meta.env && import.meta.env.DEV) {
    return "http://localhost:8000";
  }

  // 3. Production fallback uses the same origin (e.g. Docker container serving frontend + API)
  if (typeof window !== "undefined") {
    return window.location.origin.replace(/\/+$/, "");
  }

  return "";
};

export const API_BASE_URL: string = getBaseUrl();
const BASE_URL: string = API_BASE_URL;

export interface PredictionResult {
  label: "AI Generated" | "Real" | string;
  confidence: number;
  inference_time_ms: number;
  model_used?: string;
  model_display_name?: string;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  device?: string;
}

export interface ModelInfo {
  id: string;
  display_name: string;
  description: string;
  test_accuracy: number | null;
  auc_roc: number | null;
  params: string;
  avg_inference_ms_gpu: number | null;
  available: boolean;
}

export class ApiError extends Error {
  statusCode: number;

  constructor(message: string, statusCode: number) {
    super(message);
    this.name = "ApiError";
    this.statusCode = statusCode;
    Object.setPrototypeOf(this, ApiError.prototype);
  }
}

/**
 * Helper to execute fetch requests with a 25-second AbortController timeout.
 */
async function fetchWithTimeout(url: string, options: RequestInit = {}, timeoutMs: number = 25000): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    return response;
  } catch (error: any) {
    if (error.name === "AbortError") {
      throw new ApiError("Request timed out. The server may be busy.", 408);
    }
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Display-only model placeholders with NO hardcoded metrics.
 * Used so both selectable engines remain visible while stats are loading or unavailable.
 */
export const MODEL_OPTION_PLACEHOLDERS: ModelInfo[] = [
  {
    id: "efficientnet",
    display_name: "EfficientNet-B0",
    description: "Transfer-learned CNN (default model).",
    test_accuracy: null,
    auc_roc: null,
    params: "—",
    avg_inference_ms_gpu: null,
    available: true,
  },
  {
    id: "forensicnet",
    display_name: "ForensicNet",
    description: "Custom tri-stream forensic CNN (Bayar noise + 2D FFT + RGB).",
    test_accuracy: null,
    auc_roc: null,
    params: "—",
    avg_inference_ms_gpu: null,
    available: true,
  },
];

/**
 * Queries the list of available AI models and their performance metrics from the backend.
 * Throws and logs the reason if the API fails so callers never display hardcoded default stats.
 */
export async function getModels(timeoutMs: number = 25000): Promise<ModelInfo[]> {
  const url = `${BASE_URL}/api/v1/models`;
  try {
    const response = await fetchWithTimeout(url, { method: "GET" }, timeoutMs);

    if (!response.ok) {
      const err = new ApiError(
        `Failed to load model metadata from ${url} (HTTP ${response.status}).`,
        response.status
      );
      console.error("[api] getModels failed:", err.message);
      throw err;
    }

    const data: unknown = await response.json();
    if (!Array.isArray(data) || data.length === 0) {
      const err = new ApiError(
        `Invalid or empty model metadata response from ${url}.`,
        502
      );
      console.error("[api] getModels failed:", err.message, data);
      throw err;
    }

    return data as ModelInfo[];
  } catch (error: unknown) {
    if (!(error instanceof ApiError) || error.statusCode === 408) {
      const detail = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
      console.error(`[api] getModels failed (${url}): ${detail}`);
    }
    throw error;
  }
}

/**
 * Sends an image file to the backend prediction endpoint for classification using the selected model.
 */
export async function analyzeImage(file: File, model: string = "efficientnet"): Promise<PredictionResult> {
  const formData = new FormData();
  formData.append("image", file);
  formData.append("model", model);

  try {
    const response = await fetchWithTimeout(`${BASE_URL}/api/v1/predict`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      let errorDetail = "";
      try {
        const errJson = await response.json();
        errorDetail = errJson.detail || errJson.message || "";
      } catch {
        // Fallback if response body is not JSON
      }

      switch (response.status) {
        case 413:
          throw new ApiError(errorDetail || "File too large. Maximum allowed image size is 10MB.", 413);
        case 415:
          throw new ApiError(errorDetail || "Unsupported format. Only JPEG, PNG, and WEBP images are accepted.", 415);
        case 422:
          throw new ApiError(errorDetail || "Invalid image. The uploaded file is corrupted or not a valid image.", 422);
        case 429:
          throw new ApiError(errorDetail || "Too many requests. Please wait a moment before trying again.", 429);
        case 503:
          throw new ApiError(errorDetail || "Model not ready. The ML detection model is currently initializing.", 503);
        default:
          throw new ApiError("Something went wrong. Please try again.", response.status);
      }
    }

    const data: PredictionResult = await response.json();
    return data;
  } catch (error: any) {
    if (error instanceof ApiError) {
      throw error;
    }
    throw new ApiError("Something went wrong. Please try again.", 0);
  }
}

/**
 * Interface representing a single image's prediction result in a batch request.
 */
export interface BatchPredictionItemResult {
  filename: string;
  success: boolean;
  label?: "AI Generated" | "Real" | string;
  confidence?: number;
  inference_time_ms?: number;
  model_used?: string;
  model_display_name?: string;
  error?: string;
}

/**
 * Sends a list of image files to the backend batch prediction endpoint for classification using the selected model.
 */
export async function analyzeBatch(files: File[], model: string = "efficientnet"): Promise<BatchPredictionItemResult[]> {
  const formData = new FormData();
  files.forEach((file) => {
    formData.append("images", file);
  });
  formData.append("model", model);

  try {
    const response = await fetchWithTimeout(`${BASE_URL}/api/v1/predict/batch`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      let errorDetail = "";
      try {
        const errJson = await response.json();
        errorDetail = errJson.detail || errJson.message || "";
      } catch {
        // Fallback if response body is not JSON
      }

      switch (response.status) {
        case 400:
          throw new ApiError(errorDetail || "Maximum 10 images per batch request.", 400);
        case 413:
          throw new ApiError(errorDetail || "Payload too large. Maximum allowed batch size is 100MB.", 413);
        case 429:
          throw new ApiError(errorDetail || "Too many requests. Please wait a moment before trying again.", 429);
        case 503:
          throw new ApiError(errorDetail || "Model not ready. The ML detection model is currently initializing.", 503);
        default:
          throw new ApiError("Something went wrong. Please try again.", response.status);
      }
    }

    const data: BatchPredictionItemResult[] = await response.json();
    return data;
  } catch (error: any) {
    if (error instanceof ApiError) {
      throw error;
    }
    throw new ApiError("Something went wrong. Please try again.", 0);
  }
}

/**
 * Queries the health status of the backend API service.
 */
export async function checkHealth(timeoutMs: number = 10000): Promise<HealthStatus> {
  try {
    const response = await fetchWithTimeout(`${BASE_URL}/health`, {
      method: "GET",
    }, timeoutMs);

    if (!response.ok) {
      throw new ApiError(`Health check failed with status ${response.status}`, response.status);
    }

    const data: HealthStatus = await response.json();
    return {
      status: data.status,
      model_loaded: data.model_loaded,
      device: data.device,
    };
  } catch (error: any) {
    if (error instanceof ApiError) {
      throw error;
    }
    throw new ApiError("Unable to reach health check endpoint.", 0);
  }
}
