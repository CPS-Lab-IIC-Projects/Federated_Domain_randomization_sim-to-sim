"""Episode-wise randomization of Panda object and world dynamics."""

import numpy as np
import gymnasium as gym


class PhysicsRandomizationWrapper(gym.Wrapper):
    """Sample mass and friction relative to the original object and set gravity on reset."""

    def __init__(self, env, seed=None, mass_scale=(0.5, 2.0), friction_scale=(0.4, 1.6), gravity_z=(-11.3, -8.3)):
        super().__init__(env)
        self.rng = np.random.default_rng(seed)
        self.mass_scale = mass_scale
        self.friction_scale = friction_scale
        self.gravity_z = gravity_z
        self._object_id = None
        self._default_mass = None
        self._default_friction = None
        self.last_applied = {}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        sim = self.env.unwrapped.sim
        physics_client = sim.physics_client

        if self._object_id is None:
            self._object_id = sim._bodies_idx["object"]
            dyn = physics_client.getDynamicsInfo(self._object_id, -1)
            self._default_mass, self._default_friction = dyn[0], dyn[1]

        mass = self._default_mass * self.rng.uniform(*self.mass_scale)
        friction = self._default_friction * self.rng.uniform(*self.friction_scale)
        gravity = self.rng.uniform(*self.gravity_z)

        physics_client.changeDynamics(bodyUniqueId=self._object_id, linkIndex=-1,
                                       mass=mass, lateralFriction=friction)
        physics_client.setGravity(0, 0, gravity)

        self.last_applied = {"mass": mass, "friction": friction, "gravity": gravity}
        return obs, info
