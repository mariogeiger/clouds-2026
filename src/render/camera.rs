//! camera: an orbit about a point of the scene, looking with reversed depth to infinity.

use glam::{Mat4, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// The point looked at (m, world).
    pub target: Vec3,
    /// Heading of the eye seen from the target, radians counterclockwise from +x, and its
    /// elevation above the target's horizon.
    pub yaw: f32,
    pub pitch: f32,
    /// Distance from the target (m).
    pub distance: f32,
    /// Vertical field of view (radians).
    pub fov: f32,
}

impl Camera {
    pub fn eye(&self) -> Vec3 {
        let (cp, sp) = (self.pitch.cos(), self.pitch.sin());
        self.target + self.distance * Vec3::new(cp * self.yaw.cos(), cp * self.yaw.sin(), sp)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let near = (self.distance * 1e-3).clamp(0.5, 50.0);
        glam::camera::rh::proj::directx::perspective_infinite_reverse(self.fov, aspect, near) * glam::camera::rh::view::look_at_mat4(self.eye(), self.target, Vec3::Z)
    }

    /// Turns the eye about the target by a drag of (dx, dy) in fractions of the view.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * std::f32::consts::PI;
        self.pitch = (self.pitch + dy * 2.0).clamp(-0.1, 1.5);
    }

    /// Moves the target across the view by a drag of (dx, dy) in fractions of the view.
    pub fn pan(&mut self, dx: f32, dy: f32) {
        let right = Vec3::new(-self.yaw.sin(), self.yaw.cos(), 0.0);
        let forward = Vec3::new(-self.yaw.cos(), -self.yaw.sin(), 0.0);
        let scale = self.distance * (self.fov / 2.0).tan() * 2.0;
        self.target += (-dx * right + dy * forward) * scale;
    }

    /// Closer (factor < 1) or farther.
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(200.0, 80000.0);
    }
}
