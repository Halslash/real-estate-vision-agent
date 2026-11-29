/** Presentation-only formatting. Values always come from the real API. */
export function formatPercent(value?: number | null): string {
  if (value == null || !Number.isFinite(value)) return '—'
  return `${(value * 100).toFixed(1)}%`
}

export function formatCurrency(value?: number | null, currency = 'USD'): string {
  if (value == null || !Number.isFinite(value)) return '—'
  try {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency,
      currencyDisplay: 'narrowSymbol',
      maximumFractionDigits: 0,
    }).format(value)
  } catch {
    return `${Math.round(value).toLocaleString('en-US')} ${currency}`
  }
}

export function titleLabel(label?: string | null): string {
  if (!label) return 'Unavailable'
  return label.charAt(0).toUpperCase() + label.slice(1)
}

export function categoryTone(label?: string | null): string {
  const value = (label || '').toLowerCase()
  return ['low', 'average', 'high'].includes(value) ? value : 'average'
}

export function categoryDescription(label?: string | null): string {
  switch ((label || '').toLowerCase()) {
    case 'low':
      return 'Placed in the lower market-derived condition band.'
    case 'average':
      return 'Placed in the middle market-derived condition band.'
    case 'high':
      return 'Placed in the higher market-derived condition band.'
    default:
      return 'No category was produced for these inputs.'
  }
}

export function imageSourceLabel(model?: string | null, provenance?: string | null): string {
  const text = `${model || ''} ${provenance || ''}`.toLowerCase()
  if (text.includes('e0') || text.includes('mobilenet')) return 'Image only · MobileNetV2'
  if (text.includes('dino') || text.includes('multimodal')) return 'Multimodal · DINOv2'
  if (model) return model
  return 'Visual model'
}

export function formatFileSize(bytes?: number): string {
  if (!bytes || !Number.isFinite(bytes)) return ''
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
