#include "Features/DrawcallLimitFix/Integrations/IntegrationList.h"
#include "Features/OrderIndependentTransparency.h"
#include "Features/OrderIndependentTransparency/OrderIndependentTransparencyPasses.h"
#include "SceneRenderer/Api/OrderIndependentTransparency.h"
#include "SceneRenderer/Extensions/IntegrationStatus.h"
#include "SceneRenderer/Extensions/PassContext.h"
#include "SceneRenderer/Render/Epochs/GraphConditions.h"
#include "SceneRenderer/Render/Main/Resources.h"

#include <memory>

namespace DCLF::Integrations::OrderIndependentTransparency
{
	namespace
	{
		using OitMode = Api::OitMode;

		OitMode ActiveMode()
		{
			return OrderIndependentTransparencyPasses::Get().ActiveMode();
		}

		bool ActiveWriteDepth()
		{
			return OrderIndependentTransparencyPasses::Get().ActiveWriteDepth();
		}

		float DistanceThreshold()
		{
			return globals::features::orderIndependentTransparency.settings.DistanceThreshold;
		}

		void DeclareForward(org::RenderPassBuilder& a_builder, OitMode a_mode, Api::OitForwardTokens& a_out)
		{
			OrderIndependentTransparencyPasses::Get().DeclareForwardOitResources(a_builder, a_mode, a_out);
		}

		std::shared_ptr<org::RenderPass> MakePrepare(const Api::PassContext& a_context)
		{
			const auto mode = a_context.Conditions().OitMode();
			if (mode == OitMode::Off)
				return nullptr;
			const auto& main = *a_context.Main();
			return OrderIndependentTransparencyPasses::Get().MakePreparePass(main.nativeDepth, mode);
		}

		std::shared_ptr<org::RenderPass> MakeResolve(const Api::PassContext& a_context)
		{
			const auto mode = a_context.Conditions().OitMode();
			if (mode == OitMode::Off)
				return nullptr;
			const auto& main = *a_context.Main();
			const bool writeDepth = a_context.Conditions().OitWriteDepth();
			return OrderIndependentTransparencyPasses::Get().MakeResolvePass(main.native[0], main.nativeDepth, mode, writeDepth);
		}

		void Install(Api::InstallContext& a_context)
		{
			Api::SetOitForwardHooks({
				.activeMode = &ActiveMode,
				.activeWriteDepth = &ActiveWriteDepth,
				.distanceThreshold = &DistanceThreshold,
				.declareForward = &DeclareForward,
			});

			a_context.RegisterFrameTexture({
				.name = "OIT water depth copy",
				.textureRegister = 58,
				.graphResources = { OrderIndependentTransparencyPasses::kWaterDepthCopyId },
			});
			a_context.RegisterFrameTexture({
				.name = "OIT alpha only",
				.textureRegister = 43,
				.graphResources = { OrderIndependentTransparencyPasses::kAlphaOnlyId },
			});
			a_context.RegisterFrameTexture({
				.name = "OIT alpha depth",
				.textureRegister = 47,
				.graphResources = { OrderIndependentTransparencyPasses::kAlphaDepthId },
			});

			a_context.RegisterPass({
				.key = "oit.prepare",
				.passName = "cs.oit.prepare",
				.kind = Api::PassKind::Compute,
				.make = &MakePrepare,
				.cpuPipeline = true,
				.recordAtExecution = false,
				.gpuLate = false,
			});
			a_context.RegisterPass({
				.key = "oit.resolve",
				.passName = "cs.oit.resolve",
				.kind = Api::PassKind::Render,
				.make = &MakeResolve,
				.cpuPipeline = true,
				.recordAtExecution = false,
				.gpuLate = false,
			});
		}
	}

	Api::Feature Integration()
	{
		return {
			.name = "order independent transparency",
			.install = &Install,
			.status = [] { return FeatureStatus(globals::features::orderIndependentTransparency); },
		};
	}
}
