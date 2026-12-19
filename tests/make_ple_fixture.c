// Isolated PLE qualification using the vendor tiny checkpoint and its layer-0 carry.
#include "../src/lower/general.c"
#include "../src/reference/bound_text.c"
#include "../src/emit/link.c"
#include <assert.h>

int main(int argc, char **argv)
{
    assert(argc == 3);
    const char *full_table = "#define MODEL_PLE_FORMAT 1\n#define MODEL_PLE_PAYLOAD_BYTES 40960917504\n"
                             "#define MODEL_PLE_INDEX_SHA256 \"0000000000000000000000000000000000000000000000000000000000000000\"\n";
    size_t full_bytes;
    unsigned char full_digest[NGRAM_DIGEST_BYTES];
    assert(ple_link_digest(full_table, &full_bytes, full_digest) && full_bytes == UINT64_C(40960917504));
    assert(ngram_index_bytes(full_bytes) == 80001792);
    assert(!schedule_dimension(full_table, "MODEL_PLE_PAYLOAD_BYTES", UINT_MAX, &full_bytes));
    struct model m;
    model_open(&m, argv[1]);
    const struct composition *c = m.composition;
    check_ple(&m);
    assert(m.ple->layer_count == 1 && c->width == 128 && c->residual.streams == 4);
    const unsigned layer = m.ple->parts[0].layer;
    const struct block *k = c->blocks + c->run[layer].block;
    const struct op *op = k->ops;
    assert(op->tech == TECH_NGRAM);
    const struct ngram_injection_p *shape = &op->p.ngram;
    char *weight = path_join(argv[2], "weights.bin"), *schedule = path_join(argv[2], "schedule.h");
    char *exe = path_join(argv[2], "probe");
    struct payload payload = {fopen(weight, "wb"), 0};
    FILE *f = fopen(schedule, "w");
    assert(payload.file && f);
    const struct quantized_model q = {.values.model = &m};
    put_op(&payload, &q, c, op, (int)layer, NULL);
    assert(!fclose(payload.file));
    fputs("#include \"base_schedule.h\"\n", f);
    struct file_hash *exported;
    emit_ple(f, &m, weight, &exported, NULL);
    fputs("static const struct ple_w fixture_weights = {", f);
    for (enum slot s = SLOT_NGRAM_KEY; s <= SLOT_NGRAM_CONV; ++s) {
        fputs(s == SLOT_NGRAM_KEY ? "" : ", ", f);
        vector_of(f, c, op, (int)layer, s);
    }
    fprintf(f, "};\n#define FIXTURE_PLE_LAYER %u\n#define FIXTURE_PLE_TAPS %u\n#define FIXTURE_PLE_DILATION %u\n"
               "#define FIXTURE_PLE_RING %u\n#define FIXTURE_PLE_EPS %.9ef\n",
            layer, shape->taps, shape->dilation, 1 + (shape->taps - 1) * shape->dilation, shape->eps);
    assert(!fclose(f));
    char *generated = read_text(schedule, NULL);
    size_t bytes;
    unsigned char digest[NGRAM_DIGEST_BYTES];
    assert(ple_link_digest(generated, &bytes, digest));
    struct file_hash *published = link_ple(weight, exe, bytes, digest, exported);
    char *source_ple = path_join(argv[2], "weights.bin.ple"), *published_ple = path_join(argv[2], "probe.ple");
    char source_hex[65], actual_hex[65], published_hex[65];
    sha256_file(published_ple, actual_hex);
    assert(sha256_file_cached(source_ple, source_hex, exported) && !strcmp(source_hex, actual_hex));
    assert(sha256_file_cached(published_ple, published_hex, published) && !strcmp(published_hex, actual_hex));
    file_hash_free(exported), file_hash_free(published);
    free(source_ple), free(published_ple);
    free(generated);
    enum { T = 37, W = 128, STREAMS = 4, N = W * STREAMS };
    const unsigned vendor_ids[] = {19, 51, 37, 1, 19, 51, 68, 23};
    unsigned ids[T];
    float initial[T][N], expected[T][N];
    char *carry_path = path_join(argv[1], "oracle-carries.f32");
    const struct mapped carry = map_file(carry_path);
    assert(carry.size >= 8 * N * sizeof(float));
    for (unsigned t = 0; t < T; ++t) {
        ids[t] = vendor_ids[t % 8];
        memcpy(initial[t], carry.data + (t % 8) * N * sizeof(float), sizeof(initial[t]));
    }
    memcpy(expected, initial, sizeof(expected));
    float *embedding = bound_text_ple_inputs(&m, layer, ids, T);
    float *owned[6] = {0};
    struct matrix matrices[6];
    for (enum slot s = SLOT_NGRAM_KEY; s <= SLOT_NGRAM_CONV; ++s) {
        const unsigned j = (unsigned)(s - SLOT_NGRAM_KEY);
        matrices[j] = bound_text_read_weight(bound(c, op, (int)layer, s)->tensor, owned + j);
        if (s >= SLOT_NGRAM_KEY_NORM && s <= SLOT_NGRAM_CONV_NORM)
            for (unsigned i = 0; i < N; ++i) matrices[j].data[i] += 1.f;
    }
    const struct ngram_weights w = {matrices[0].data, matrices[1].data, matrices[2].data, matrices[3].data,
                                     matrices[4].data, matrices[5].data};
    const struct ngram_shape p = {STREAMS, W, shape->embed, shape->taps, shape->dilation, shape->eps};
    reference_ngram(&p, &w, expected[0], embedding, T, NULL);
    char *expected_path = path_join(argv[2], "vector.bin");
    f = fopen(expected_path, "wb");
    assert(f && fwrite(ids, sizeof(ids), 1, f) == 1 && fwrite(initial, sizeof(initial), 1, f) == 1 &&
           fwrite(expected, sizeof(expected), 1, f) == 1 && !fclose(f));
    for (unsigned j = 0; j < 6; ++j) free(owned[j]);
    unmap_file(carry);
    free(embedding), free(carry_path), free(expected_path), free(weight), free(schedule), free(exe), free(place);
    model_close(&m);
}
