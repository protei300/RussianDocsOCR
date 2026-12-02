<script setup lang="ts">
import { computed } from 'vue'
import { useStore } from 'vuex'
import type { BarcodeData } from '@/types'

const props = defineProps<{
    barcode: BarcodeData | null | undefined
    compact?: boolean
}>()

const store = useStore()

const FIELD_ORDER: [string, string, boolean][] = [
    ['licence_number', 'Licence number', true],
    ['last_name', 'Last name', false],
    ['first_name', 'First name', false],
    ['middle_name', 'Middle name', false],
    ['birth_date', 'Birth date', true],
    ['issue_date', 'Issue date', true],
    ['expiration_date', 'Expiration date', true],
    ['categories', 'Categories', true],
    ['gibdd_code', 'GIBDD code', true],
    ['act_number', 'Act number', true],
    ['act_date', 'Act date', true],
    ['zags_code', 'ZAGS code', true],
    ['series', 'Blank series', false],
    ['number', 'Blank number', true],
    ['tail', 'Control tail', true],
]

const SKIP_KEYS = new Set(['licence_number_digits'])

interface BarcodeRow {
    key: string
    label: string
    value: string
    chips: string[] | null
    mono: boolean
}

const parsedRows = computed<BarcodeRow[]>(() => {
    const parsed = props.barcode?.parsed
    if (!parsed || typeof parsed !== 'object') return []

    const out: BarcodeRow[] = []
    const seen = new Set<string>()
    for (const [key, label, mono] of FIELD_ORDER) {
        if (!(key in parsed) || parsed[key] == null || parsed[key] === '') continue
        seen.add(key)
        const raw = parsed[key]
        if (Array.isArray(raw)) {
            const items = raw.map((x) => String(x)).filter(Boolean)
            if (items.length) out.push({ key, label, value: items.join(', '), chips: items, mono })
        } else {
            out.push({ key, label, value: String(raw), chips: null, mono })
        }
    }
    for (const [key, raw] of Object.entries(parsed)) {
        if (seen.has(key) || SKIP_KEYS.has(key) || raw == null || raw === '') continue
        out.push({
            key,
            label: key.replace(/_/g, ' '),
            value: Array.isArray(raw) ? raw.map(String).join(', ') : String(raw),
            chips: Array.isArray(raw) ? raw.map(String) : null,
            mono: false,
        })
    }
    return out
})

const metaSummary = computed(() => {
    const parts: string[] = []
    if (props.barcode?.encoding) parts.push(props.barcode.encoding)
    if (props.barcode?.byte_length != null) parts.push(`${props.barcode.byte_length} B`)
    return parts.join(' · ')
})

function copyText(value: string, label: string): void {
    void navigator.clipboard.writeText(value)
    store.dispatch('ui/toast', { kind: 'success', title: 'Copied', message: label })
}
</script>

<template>
  <div v-if="barcode" :class="['bc-box', compact ? 'bc-compact' : 'card u-overflow-hidden']">
    <div class="bc-head">
      <div class="bc-title-row">
        <span class="bc-title">Barcode</span>
        <span class="era-chip u-mono">{{ barcode.format }}</span>
      </div>
      <span v-if="metaSummary" class="u-muted u-mono bc-meta">{{ metaSummary }}</span>
    </div>

    <div v-if="barcode.conflicting_barcodes" class="bc-conflict">
      Multiple conflicting barcodes were detected on this document.
    </div>

    <table v-if="parsedRows.length" class="table">
      <tbody>
        <tr v-for="row in parsedRows" :key="row.key">
          <td class="fld-name bc-key">{{ row.label }}</td>
          <td>
            <div v-if="row.chips" class="bc-chips">
              <span v-for="c in row.chips" :key="c" class="era-chip u-mono bc-chip">{{ c }}</span>
            </div>
            <span v-else :class="['bc-val', { 'u-mono': row.mono }]" lang="ru">{{ row.value }}</span>
          </td>
          <td style="width:36px">
            <button class="bc-copy" title="Copy" @click="copyText(row.value, row.label)">⧉</button>
          </td>
        </tr>
      </tbody>
    </table>

    <div v-else class="bc-empty">
      <template v-if="barcode.encoding === 'binary_unparsed'">
        Opaque binary GIBDD payload ({{ barcode.byte_length ?? 0 }} B) — field parsing is not available for signed binary packets.
      </template>
      <template v-else>
        Barcode decoded, but payload did not match a structured Russian document format.
      </template>
    </div>

    <details v-if="barcode.raw_text" class="bc-raw">
      <summary>
        Raw payload
        <button class="btn btn-sm btn-ghost" @click.prevent.stop="copyText(barcode.raw_text!, 'Barcode payload')">Copy</button>
      </summary>
      <pre class="u-mono">{{ barcode.raw_text }}</pre>
    </details>
  </div>
</template>

<style scoped>
.bc-compact{border:1px solid var(--color-border-light);border-radius:8px;overflow:hidden;
  background:var(--color-card);margin-top:12px;}
.bc-head{display:flex;align-items:center;justify-content:space-between;gap:10px;
  padding:12px 16px;border-bottom:1px solid var(--color-border-light);}
.bc-compact .bc-head{padding:10px 14px;}
.bc-title-row{display:flex;align-items:center;gap:4px;}
.bc-title{font-size:14px;font-weight:700;color:var(--color-text);}
.bc-compact .bc-title{font-size:13px;}
.bc-meta{font-size:11px;}
.bc-conflict{padding:10px 16px;background:var(--color-red-light);color:var(--color-red);
  font-size:12px;font-weight:600;border-bottom:1px solid var(--color-border-light);}
.bc-key{width:140px;}
.bc-val{font-size:13px;font-weight:600;color:var(--color-text);overflow-wrap:anywhere;}
.bc-chips{display:flex;flex-wrap:wrap;gap:4px;}
.bc-chip{margin-left:0;}
.bc-copy{width:26px;height:26px;border:1px solid var(--color-border);border-radius:6px;
  background:var(--color-card);cursor:pointer;color:var(--color-text-sub);font-size:12px;}
.bc-copy:hover{border-color:var(--color-primary);color:var(--color-primary);}
.bc-empty{padding:12px 16px;font-size:12px;color:var(--color-text-muted);line-height:1.45;}
.bc-raw{border-top:1px solid var(--color-border-light);}
.bc-raw>summary{padding:9px 16px;cursor:pointer;font-size:12px;font-weight:600;
  color:var(--color-text-sub);display:flex;align-items:center;justify-content:space-between;list-style:none;}
.bc-raw>summary::-webkit-details-marker{display:none;}
.bc-raw pre{margin:0;padding:0 16px 12px;font-size:11px;line-height:1.45;
  color:var(--color-text-sub);white-space:pre-wrap;overflow-wrap:anywhere;max-height:160px;overflow:auto;}
</style>
