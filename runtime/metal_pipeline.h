#pragma once

#import <Metal/Metal.h>
#include <stdio.h>
#include <unistd.h>

// Metal accepts only file URLs for binary archives. It retains the archive after opening it.
static id<MTLBinaryArchive> metal_open_archive(id<MTLDevice> device, const void *bytes, size_t count)
{
    NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:@"modelc-metal.XXXXXX"];
    char *name = strdup(path.fileSystemRepresentation);
    if (!name) return nil;
    int fd = mkstemp(name);
    if (fd < 0) { free(name); return nil; }
    FILE *f = fdopen(fd, "wb");
    bool written = false;
    if (f) {
        size_t n = fwrite(bytes, 1, count, f);
        written = fclose(f) == 0 && n == count;
    } else close(fd);
    NSError *error = nil;
    id<MTLBinaryArchive> archive = nil;
    if (written) {
        MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
        desc.url = [NSURL fileURLWithPath:@(name)];
        archive = [device newBinaryArchiveWithDescriptor:desc error:&error];
    }
    unlink(name);
    free(name);
    if (!archive) fprintf(stderr, "metal: cannot open embedded pipeline archive: %s\n",
                          error ? error.localizedDescription.UTF8String : "temporary file I/O");
    return archive;
}

static id<MTLComputePipelineState> metal_pipeline(id<MTLDevice> device, id<MTLFunction> function,
                                                   id<MTLBinaryArchive> archive, MTLPipelineOption options, NSError **error)
{
    if (!archive && (options & MTLPipelineOptionFailOnBinaryArchiveMiss)) {
        if (error) *error = [NSError errorWithDomain:@"C2Si.Metal" code:1
                              userInfo:@{NSLocalizedDescriptionKey: @"required Metal binary archive missing"}];
        return nil;
    }
    if (!archive) return [device newComputePipelineStateWithFunction:function error:error];
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = function;
    desc.binaryArchives = @[archive];
    return [device newComputePipelineStateWithDescriptor:desc options:options reflection:nil error:error];
}
