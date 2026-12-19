// Token-major storage commits only the visible prefix, even with many draft layers.
static void *df_plane(unsigned pos, unsigned layer, unsigned plane)
{
    size_t i = ((size_t)(pos % DF_WINDOW) * DF_L + layer) * 2 + plane;
    return df.cache.base + i * DF_KV * (df.half ? sizeof(__fp16) : sizeof(float));
}

static void df_store(void *dst, const float *x)
{
    if (!df.half) {
        memcpy(dst, x, DF_KV * sizeof(float));
        return;
    }
    for (unsigned i = 0; i < DF_KV; i += 4)
        vst1_f16((__fp16 *)dst + i, vcvt_f16_f32(vld1q_f32(x + i)));
}

static const float *df_head(unsigned pos, unsigned layer, unsigned plane, unsigned offset, float *tmp)
{
    const void *src = df_plane(pos, layer, plane);
    if (!df.half) return (const float *)src + offset;
    for (unsigned i = 0; i < DF_D; i += 4)
        vst1q_f32(tmp + i, vcvt_f32_f16(vld1_f16((const __fp16 *)src + offset + i)));
    return tmp;
}

// disk5 keeps scratch on a retained prefix. Only the target checkpoint determines
// which rows are still causal. Pending rows can be projected from their saved taps.
static unsigned df_rewind(unsigned keep)
{
    // shortcut: after a wrap recompute the prompt until both rings track their oldest valid row.
    if (df.wrapped || keep > df.captured || !df.features.used || !df.scales.used ||
        (df.committed && !df.cache.used)) keep = 0;
    df.wrapped = false;
    df.captured = keep;
    if (df.committed > keep) df.committed = keep;
    return keep;
}
