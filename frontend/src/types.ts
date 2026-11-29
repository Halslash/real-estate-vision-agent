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
  }
  price: {
    available: boolean
    detail: string
    documented_reference?: Record<string, string>
  }
  warnings: string[]
}
