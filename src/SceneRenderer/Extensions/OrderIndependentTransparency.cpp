#include "SceneRenderer/Api/OrderIndependentTransparency.h"

namespace SceneRenderer::Api
{
	namespace
	{
		OitForwardHooks g_oitForwardHooks{};
	}

	void SetOitForwardHooks(const OitForwardHooks& a_hooks)
	{
		g_oitForwardHooks = a_hooks;
	}

	const OitForwardHooks& GetOitForwardHooks()
	{
		return g_oitForwardHooks;
	}
}
