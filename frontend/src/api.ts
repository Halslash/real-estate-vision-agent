import type { AnalysisResponse, FormOptions, Health, ModelInfo, Status } from './types'

export class ApiError extends Error {
  status: number
  code?: string
  fields: Record<string, unknown>

  constructor(status: number, detail: unknown) {
    let message = `Request failed (${status})`
    let parsed: Record<string, unknown> = {}
    if (typeof detail === 'string') {
      message = detail
    } else if (Array.isArray(detail)) {
      // FastAPI/Pydantic field validation errors.
      message = detail.map((item) => {
        const field = Array.isArray(item?.loc) ? item.loc.slice(1).join('.') : 'input'
        return `${field}: ${item?.msg ?? 'invalid value'}`
      }).join('; ')
    } else if (detail && typeof detail === 'object') {
      parsed = detail as Record<string, unknown>
      if (typeof parsed.message === 'string') message = parsed.message
    }
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = typeof parsed.error === 'string' ? parsed.error : undefined
    this.fields = parsed
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    const detail = await response.json().catch(() => null)
    throw new ApiError(response.status, detail?.detail ?? detail)
  }
  return response.json()
}

export const api = {
  health: () => request<Health>('/api/health'),
  status: () => request<Status>('/api/status'),
  modelInfo: () => request<ModelInfo>('/api/model-info'),
  formOptions: () => request<FormOptions>('/api/form-options'),
  analyze: async (bed: number, bath: number, cityId: number, image?: File, sqft?: number): Promise<AnalysisResponse> => {
    const form = new FormData()
    form.append('bed', String(bed))
    form.append('bath', String(bath))
    form.append('city_id', String(cityId))
    if (sqft !== undefined) form.append('sqft', String(sqft))
    if (image) form.append('image', image)
    return request<AnalysisResponse>('/api/analyze', { method: 'POST', body: form })
  },
}
