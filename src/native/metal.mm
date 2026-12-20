#import <Metal/Metal.h>
#include <cstdio>
#include <mutex>
using I = int64_t;
static const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void tensor(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],
 device float* c [[buffer(2)]], constant uint3& p [[buffer(3)]],uint t [[thread_position_in_grid]]){
 uint op=p.x,n=p.y,k=p.z;
 if(op==0){float sum=0;for(uint i=0;i<k;i++)sum+=a[t/n*k+i]*b[i*n+t%n];c[t]=sum;}
 else if(op==1)c[t]=a[t]+b[t%k];
 else if(op==2)c[t]=max(a[t],0.f);
 else if(op==3)c[t]=a[t]/(1.f+exp(-a[t]));
 else if(op==4)c[t]=a[t]*b[t];
 else if(op==6||op==7){float v=a[t]+b[t%k];c[t]=op==6?max(v,0.f):v/(1.f+exp(-v));}
 else if(op==8)c[t]=a[t]/(1.f+exp(-a[t]))*b[t];
 else {uint base=t*n;float mx=a[base],s=0;
 for(uint j=1;j<n;j++)mx=max(mx,a[base+j]);
 for(uint j=0;j<n;j++){float v=exp(a[base+j]-mx);c[base+j]=v;s+=v;}
 for(uint j=0;j<n;j++)c[base+j]/=s;
 }
}
)msl";
int metal(int op, const float *a, const float *b, float *c, I m, I n, I k) {
  @autoreleasepool {
    static id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev)
      return 1;
    static id<MTLCommandQueue> queue = [dev newCommandQueue];
    static id<MTLComputePipelineState> pipeline;
    static std::once_flag flag;
    std::call_once(flag, [] {
      NSError *err = nil;
      auto lib =
          [dev newLibraryWithSource:[NSString stringWithUTF8String:source]
                            options:nil
                              error:&err];
      if (lib)
        pipeline = [dev newComputePipelineStateWithFunction:
                            [lib newFunctionWithName:@"tensor"]
                                                      error:&err];
      if (!pipeline)
        fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
    });
    if (!pipeline)
      return 2;
    auto cmd = [queue commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    auto opts = MTLResourceStorageModeShared;
    auto A = [dev newBufferWithBytes:a
                              length:4 * m * (op == 0 ? k : n)
                             options:opts];
    auto B = [dev newBufferWithBytes:b
                              length:4 * (op == 0 ? k * n
                                          : (op == 1 || op == 6 || op == 7) ? k
                                          : (op == 4 || op == 8) ? m * n
                                                                 : 1)
                             options:opts];
    auto C = [dev newBufferWithLength:4 * m * n options:opts];
    if (!A || !B || !C || !enc)
      return 3;
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:A offset:0 atIndex:0];
    [enc setBuffer:B offset:0 atIndex:1];
    [enc setBuffer:C offset:0 atIndex:2];
    unsigned p[4] = {(unsigned)op, (unsigned)n, (unsigned)k, 0};
    [enc setBytes:p length:sizeof(p) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(op == 5 ? m : m * n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      return 4;
    memcpy(c, C.contents, 4 * m * n);
    return 0;
  }
}
