<script setup lang="ts">
import { computed } from 'vue'
import type { AuthenticityCheck, AuthenticityCheckStatus, AuthenticityReport, AuthenticityStatus } from '@/types'

const props = defineProps<{
    authenticity: AuthenticityReport | null | undefined
    compact?: boolean
}>()

const CHECK_LABELS: Record<string, string> = {
    spread_numbers_match: 'Spread numbers (p.2 / p.3 / MRZ)',
    series_era_triangle: 'Series & blank era',
    issuer_era_consistent: 'Issuing authority era',
    series_region_okato: 'Region code (OKATO)',
    fms_code_lookup: 'Subdivision code (FMS)',
    ext_series_type_match: 'Series & validity period',
    ext_sex_match: 'Sex consistency',
    ext_name_translit: 'Name transliteration',
    dl_number_format: 'Licence number format',
    dl_categories_valid: 'Driving categories',
    dl_region_match: 'Region & GIBDD code',
    dl_era_consistent: 'Blank era & issue date',
    dl_name_translit: 'Name transliteration',
    dl_back_pdf417_decoded: 'PDF417 barcode integrity',
    dl_back_pdf417_match: 'Front vs PDF417 barcode',
    birthcert_qr_match: 'EGR ZAGS QR cross-check',
    grayscale_copy: 'Color scan check',
    photo_red_pattern: 'Photo crimson border',
    guilloche_integrity: 'Guilloche background',
    ghost_photo_present: 'Biometric ghost photo',
    carrier_spoofing: 'Carrier spoofing (Print / LCD)',
}

const STATUS_RANK: Record<AuthenticityCheckStatus, number> = {
    suspect: 0,
    warn: 1,
    ok: 2,
    not_applicable: 3,
}

function overallClass(status: AuthenticityStatus): string {
    if (status === 'clean') return 'q-good'
    if (status === 'review') return 'q-warn'
    if (status === 'suspect') return 'q-bad'
    return 'q-unknown'
}

function checkClass(status: AuthenticityCheckStatus): string {
    if (status === 'ok') return 'q-good'
    if (status === 'warn') return 'q-warn'
    if (status === 'suspect') return 'q-bad'
    return 'q-unknown'
}

function checkPillLabel(status: AuthenticityCheckStatus): string {
    return status === 'not_applicable' ? 'n/a' : status
}

function checkLabel(id: string): string {
    return CHECK_LABELS[id] ?? id.replace(/_/g, ' ')
}

function formatScore(score: number | null | undefined): string | null {
    if (score == null || Number.isNaN(score)) return null
    return Math.abs(score) >= 10 ? score.toFixed(1) : score.toFixed(2)
}

interface CheckRow {
    id: string
    label: string
    check: AuthenticityCheck
    scoreText: string | null
}

const rows = computed<CheckRow[]>(() => {
    const map = props.authenticity?.checks ?? {}
    return Object.entries(map)
        .map(([id, check]) => ({
            id,
            label: checkLabel(id),
            check,
            scoreText: formatScore(check.score),
        }))
        .sort((a, b) => (STATUS_RANK[a.check.status] ?? 9) - (STATUS_RANK[b.check.status] ?? 9))
})

const activeCount = computed(() =>
    rows.value.filter((r) => r.check.status !== 'not_applicable').length)
</script>

<template>
  <div v-if="authenticity" :class="['auth-box', compact ? 'auth-compact' : 'card card-pad']">
    <div class="auth-head">
      <div class="auth-title-row">
        <span class="auth-title">Authenticity</span>
        <span v-if="rows.length" class="u-muted auth-count">
          {{ activeCount }}/{{ rows.length }} active
        </span>
      </div>
      <span :class="['q-pill', 'auth-overall', overallClass(authenticity.status)]">
        {{ authenticity.status }}
      </span>
    </div>

    <div v-if="!rows.length" class="auth-empty">
      No authenticity checks apply to this document type.
    </div>

    <div v-else class="auth-list">
      <div v-for="row in rows" :key="row.id"
           :class="['auth-row', { muted: row.check.status === 'not_applicable' }]">
        <div class="auth-info">
          <div class="auth-name">{{ row.label }}</div>
          <div v-if="row.check.reason && row.check.status !== 'ok'"
               class="auth-reason" lang="ru">{{ row.check.reason }}</div>
        </div>
        <div class="auth-right">
          <span v-if="row.scoreText" class="auth-score u-mono">{{ row.scoreText }}</span>
          <span :class="['q-pill', checkClass(row.check.status)]">
            {{ checkPillLabel(row.check.status) }}
          </span>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.auth-compact{border:1px solid var(--color-border-light);border-radius:8px;padding:12px 14px;
  background:var(--color-card);margin-top:12px;}
.auth-head{display:flex;align-items:center;justify-content:space-between;gap:10px;
  padding-bottom:10px;border-bottom:1px solid var(--color-border-light);}
.auth-title-row{display:flex;align-items:baseline;gap:8px;}
.auth-title{font-size:14px;font-weight:700;color:var(--color-text);}
.auth-compact .auth-title{font-size:13px;}
.auth-count{font-size:11px;font-weight:500;}
.auth-overall{height:22px;padding:0 9px;font-size:11px;text-transform:uppercase;letter-spacing:.04em;}
.auth-empty{padding-top:10px;font-size:12px;color:var(--color-text-muted);}
.auth-list{display:flex;flex-direction:column;gap:8px;padding-top:10px;}
.auth-row{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;font-size:13px;}
.auth-row.muted{opacity:.68;}
.auth-info{min-width:0;flex:1;}
.auth-name{color:var(--color-text-sub);font-weight:500;line-height:1.35;}
.auth-reason{font-size:11.5px;color:var(--color-text-muted);margin-top:2px;line-height:1.35;
  overflow-wrap:anywhere;}
.auth-right{display:flex;align-items:center;gap:6px;flex:0 0 auto;}
.auth-score{font-size:11px;color:var(--color-text-muted);}
</style>
