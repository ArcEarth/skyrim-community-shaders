#pragma once

#include <cstdint>

namespace RE
{
	class BSGeometry;
}

namespace ETVertexStretch
{
	struct Result
	{
		std::uint32_t refSlot = 0;  // Raw SRV descriptor heap slot (BufferRef::viewSlot) for ByteAddressBuffer reads
		float lu0 = 0.0f;
		float lv0 = 0.0f;
	};

	/** @brief Builds (or returns cached) per-vertex smooth stretch buffer on HostVisibleCoherent ORG memory. Game/render thread safe via mutex. */
	Result GetOrBuild(RE::BSGeometry* a_geometry);

	/** @brief Evicts oversized cache entries safely after GPU retirement. */
	void Trim();

	/** @brief Monotonic generation bumped whenever cached GPU buffers are cleared or evicted. */
	std::uint64_t Generation() noexcept;

	/** @brief Releases all cached GPU buffers via ReleaseAfterGpu (call on GameReset / FormsUnloading / ClearShaderCache). */
	void Clear();
}
