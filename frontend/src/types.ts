export interface Health {
  status: string
  version: string
  demo_mode: boolean
}

export interface ModelAvailability {
  available: boolean
  kind: string
  detail: string
}

export interface Status {
  demo_mode: boolean
  models: Record<string, ModelAvailability>
}

export interface Metric {
  name: string
  value: string
  split: string
  source: string
}

export interface ModelInfo {
  description: string
  label_names: string[]
  tabular_input_features: string[]
  metrics: Metric[]
  documented_limitations: string[]
}

export interface CityOption {
  id: number
  name: string
}

export interface FormOptions {
  cities: CityOption[]
}

export interface AnalysisResponse {
  demo_mode: boolean
  structural: {
    label: string
    confidence: number
    probabilities: Record<string, number>
    model_available: boolean
    provenance: string
  }
  image: {
    received: boolean
    analysed: boolean
    detail: string
    label?: string | null
    confidence?: number | null
    probabilities?: Record<string, number> | null
    condition_score?: number | null
    model?: string | null
    provenance?: string | null
    checkpoint_sha256?: string | null
    label_config_version?: string | null
  }
  price: {
    available: boolean
    detail: string
    estimate?: number | null
    currency?: string | null
    selected_model?: string | null
    fit_split?: string | null
    provenance?: string | null
    visual_feature_source?: string | null
    documented_reference?: Record<string, string>
  }
  warnings: string[]
}
