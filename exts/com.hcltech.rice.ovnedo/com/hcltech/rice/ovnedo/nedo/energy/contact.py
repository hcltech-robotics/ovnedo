# Adapted for ovnedo from zhojyu/nedo at 7fdfb8c.
import warp as wp


@wp.func
def contact_potential(distance: float, radius: float, stiffness: float):
    penetration = wp.max(radius - distance, 0.0)
    load = stiffness * (penetration / radius) * penetration
    return load * penetration / 3.0, load


@wp.func
def friction_work(relative: wp.vec3, normal: wp.vec3, load: float, epsilon: float):
    tangent = relative - wp.dot(relative, normal) * normal
    distance = wp.length(tangent)
    ratio = wp.min(distance / epsilon, 1.0)
    value = load * (distance - epsilon / 3.0)
    derivative = load
    if distance < epsilon:
        value = load * distance * ratio * (1.0 - ratio / 3.0)
        derivative = load * ratio * (2.0 - ratio)
    gradient = wp.vec3(0.0)
    if distance > 0.0:
        gradient = derivative * (tangent / distance)
        gradient -= wp.dot(gradient, normal) * normal
    return value, gradient
