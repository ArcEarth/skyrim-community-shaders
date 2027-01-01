#include "Common/OrgResources.hlsli"

struct OitPreparePush
{
	uint Width;
	uint Height;
	uint ClearPpll;
	uint Pad;
};

#if defined(CLEAR_PPLL)
#	define OIT_PREPARE_RESOURCES(X)                  \
		X(SRV, Texture2D<float>, NativeDepth, 0)      \
		X(UAV, RWTexture2D<float>, WaterDepthCopy, 0) \
		X(UAV, RWStructuredBuffer<uint>, OitHeader, 1)  \
		X(UAV, RWStructuredBuffer<uint4>, OitNodes, 2)  \
		X(PUSH, OitPreparePush, Params, 0)
#else
#	define OIT_PREPARE_RESOURCES(X)                  \
		X(SRV, Texture2D<float>, NativeDepth, 0)      \
		X(UAV, RWTexture2D<float>, WaterDepthCopy, 0) \
		X(PUSH, OitPreparePush, Params, 0)
#endif
ORG_PUSH_BLOCK(OIT_PREPARE_RESOURCES(ORG_HANDLE))
OIT_PREPARE_RESOURCES(ORG_RESOURCE)

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
	if (tid.x >= Params.Width || tid.y >= Params.Height)
		return;

	WaterDepthCopy[tid.xy] = NativeDepth.Load(int3(tid.xy, 0));

#if defined(CLEAR_PPLL)
	if (Params.ClearPpll != 0u) {
		OitHeader[tid.y * Params.Width + tid.x] = 0u;
		if ((tid.x | tid.y) == 0u)
			OitNodes[0] = uint4(0u, 0u, 0u, 0u);
	}
#endif
}
