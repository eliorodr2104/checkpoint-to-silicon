// Satisfy the generated driver interface while compiling the real runtime kernels.
static void block_step(struct compiled_model *model, const unsigned *ids, unsigned T, unsigned position,
                       float *logits, bool all)
{
    (void)model, (void)ids, (void)T, (void)position, (void)logits, (void)all;
    abort();
}

#if GPU_PREFILL
static void gpu_weights(struct gpu_layer *layers)
{
    (void)layers;
    abort();
}
#endif
