#pragma once

#include "ClothColliderRig.h"

namespace ClothSim
{
	/** @brief Records a timed radial blast or directional impulse (thread-safe ring buffer, cap 16). */
	void RecordExplosionImpulse(
		const RE::NiPoint3& a_worldPos,
		float a_radius,
		float a_strength,
		const RE::NiPoint3& a_dir = { 0.0f, 0.0f, 0.0f },
		float a_duration = 0.35f);

	/** @brief Updates timed explosion impulses, snapshots active projectile/shout jets, and queries WetnessEffects once per frame. */
	void UpdateWorldForcesAndWeather(float a_dt);

	/** @brief Clears cached env probes, wetness state, and active impulses on game/scene reset. */
	void ResetWorldInteractionState();

	/**
	 * @brief Appends Tier 1 (mount & nearby actor capsules), Tier 2 (Havok environment contact planes:
	 * sloped ground, sitting furniture, nearby walls with distance-tiered LOD & stationary caching),
	 * Tier 3 (water height/buoyancy/drag), gameplay forces, and per-actor wetness state into a_ioState.
	 *
	 * Called once per actor per frame after EvaluateResolvedBodyColliderRig().
	 */
	void EvaluateWorldInteraction(
		RE::Actor* a_ownerActor,
		const RE::NiTransform& a_rootWorld,
		const RE::NiTransform& a_invRootWorld,
		float a_radiusScale,
		float a_cameraDist,
		float a_frameDt,
		bool a_collideActors,
		bool a_collideEnv,
		bool a_enableWater,
		bool a_enableForces,
		bool a_enableWetness,
		ColliderRigState& a_ioState);
}
