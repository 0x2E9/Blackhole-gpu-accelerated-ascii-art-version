
import math
import time
import sys

import pygame
import moderngl
import numpy as np




DURATION = 90.0
TARGET_FPS = 60

RENDER_SCALE = 0.65
BLOOM_SCALE = 0.5



VERTEX_SHADER = """
#version 330

in vec2 in_position;
out vec2 uv;

void main() {
    uv = in_position * 0.5 + 0.5;
    gl_Position = vec4(in_position, 0.0, 1.0);
}
"""




SCENE_SHADER = """
#version 330

uniform vec2 resolution;
uniform float time;

in vec2 uv;
out vec4 fragColor;

#define PI 3.14159265359

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));

    return mix(
        mix(a, b, f.x),
        mix(c, d, f.x),
        f.y
    );
}

float fbm(vec2 p) {
    float result = 0.0;
    float amplitude = 0.5;

    for (int i = 0; i < 5; i++) {
        result += noise(p) * amplitude;
        p *= 2.0;
        amplitude *= 0.5;
    }

    return result;
}




vec3 stars(vec2 p) {
    vec2 grid = p * 240.0;
    vec2 cell = floor(grid);
    vec2 local = fract(grid);

    float h = hash21(cell);
    float h2 = hash21(cell + 17.3);

    vec2 position = vec2(
        hash21(cell + 2.1),
        hash21(cell + 8.3)
    );

    float distanceToStar = length(local - position);

    float radius = mix(0.012, 0.045, h2);

    float brightness = 1.0 - smoothstep(
        0.0, radius, distanceToStar
    );

    brightness *= step(0.993, h);

    brightness *= (
        0.75 + 0.25 *
        sin(time * 2.0 + h * 80.0)
    );

    vec3 tint = mix(
        vec3(0.55, 0.70, 1.0),
        vec3(1.0, 0.80, 0.58),
        h2
    );

    return tint * brightness * 2.2;
}




vec3 sky(vec3 direction) {
    vec2 skyUV = vec2(
        atan(direction.x, direction.z) / (2.0 * PI) + 0.5,
        asin(clamp(direction.y, -1.0, 1.0)) / PI + 0.5
    );

    vec2 p = (skyUV - 0.5) * vec2(2.0, 1.0);

    float n1 = fbm(p * 4.0 + time * 0.006);
    float n2 = fbm(p * 9.0 - time * 0.009);

    float clouds = smoothstep(
        0.35, 0.85, n1 * 0.7 + n2 * 0.3
    );

    vec3 color = vec3(0.002, 0.003, 0.012);

    color += vec3(0.08, 0.035, 0.19) * clouds;
    color += vec3(0.025, 0.07, 0.18) * clouds * clouds;

    color += stars(p);

    return color;
}




vec3 diskEmission(vec3 position, vec3 photonDirection) {
    float radius = length(position);

    if (radius < 6.0 || radius > 25.0) {
        return vec3(0.0);
    }

    float angle = atan(position.z, position.x);

    float temperature =
        pow(6.0 / radius, 0.75) *
        pow(
            max(1.0 - sqrt(6.0 / radius), 0.0),
            0.25
        );

    float turbulence = fbm(vec2(
        angle * 5.0 + time * 0.35,
        radius * 0.8 - time * 0.6
    ));

    float turbulence2 = fbm(vec2(
        angle * 12.0 - time * 0.7,
        radius * 1.8 + time * 0.3
    ));

    float spiral = sin(
        angle * 5.0 -
        time * 1.8 / (radius * 0.12 + 0.5) +
        radius * 2.0
    );

    float structure =
        turbulence * 0.45 +
        turbulence2 * 0.30 +
        spiral * 0.25;

    float radialFade =
        smoothstep(6.0, 7.0, radius) *
        (1.0 - smoothstep(21.0, 25.0, radius));

    float orbitalSpeed = min(
        sqrt(1.0 / max(radius - 2.0, 0.001)),
        0.85
    );

    vec3 orbitalVelocity = normalize(
        vec3(position.z, 0.0, -position.x)
    );

    orbitalVelocity *= orbitalSpeed;

    float mu = dot(orbitalVelocity, -photonDirection);

    float gamma = inversesqrt(
        max(1.0 - orbitalSpeed * orbitalSpeed, 0.01)
    );

    float doppler = 1.0 / (
        gamma * max(1.0 - mu, 0.1)
    );

    float redshift = sqrt(
        max(1.0 - 2.0 / radius, 0.001)
    );

    float heat = clamp(
        temperature * doppler * redshift / 0.49,
        0.0,
        1.5
    );

    vec3 color = mix(
        vec3(0.35, 0.012, 0.003),
        vec3(1.0, 0.16, 0.018),
        smoothstep(0.0, 0.45, heat)
    );

    color = mix(
        color,
        vec3(1.0, 0.62, 0.20),
        smoothstep(0.35, 0.85, heat)
    );

    color = mix(
        color,
        vec3(1.0, 0.96, 0.83),
        smoothstep(0.8, 1.15, heat)
    );

    float emissivity = pow(
        max(temperature / 0.49, 0.0),
        3.0
    );

    emissivity *= pow(doppler * redshift, 3.0);

    float brightness =
        emissivity *
        (0.72 + structure * 0.65) *
        radialFade *
        3.0;

    return color * brightness;
}




vec3 traceRay(vec3 cameraPosition, vec3 rayDirection) {

    float D = length(cameraPosition);

    vec3 radial = normalize(cameraPosition);

    float radialVelocity = dot(rayDirection, radial);

    vec3 tangent =
        rayDirection - radial * radialVelocity;

    float tangentLength = length(tangent);

    if (tangentLength < 0.00001) {
        return vec3(0.0);
    }

    vec3 transverse = tangent / tangentLength;

    float impact = D * tangentLength;

    float u = 1.0 / D;
    float du = -radialVelocity / impact;

    float phi = 0.0;

    vec3 previousPosition = cameraPosition;
    float previousY = cameraPosition.y;

    bool captured = false;
    bool foundDisk = false;

    vec3 hitPosition = vec3(0.0);
    vec3 hitDirection = rayDirection;

    for (int i = 0; i < 260; i++) {

        float acceleration = -u + 3.0 * u * u;

        du += acceleration * 0.025;
        u += du * 0.025;
        phi += 0.025;

        if (u >= 0.5) {
            captured = true;
            break;
        }

        if (u <= 0.0) {
            break;
        }

        float radius = 1.0 / u;

        vec3 orbitDirection =
            radial * cos(phi) +
            transverse * sin(phi);

        vec3 currentPosition =
            radius * orbitDirection;

        if (
            previousY * currentPosition.y <= 0.0 &&
            phi > 0.02
        ) {

            float denominator =
                previousY - currentPosition.y;

            float fraction = abs(denominator) > 0.00001
                ? previousY / denominator
                : 0.0;

            fraction = clamp(fraction, 0.0, 1.0);

            vec3 intersection = mix(
                previousPosition,
                currentPosition,
                fraction
            );

            float diskRadius = length(intersection.xz);

            if (
                diskRadius >= 6.0 &&
                diskRadius <= 25.0
            ) {

                float drDphi = -du / (u * u);

                vec3 radialDirection =
                    radial * cos(phi) +
                    transverse * sin(phi);

                vec3 angularDirection =
                    -radial * sin(phi) +
                    transverse * cos(phi);

                vec3 pathDirection = normalize(
                    radialDirection * drDphi +
                    angularDirection * radius
                );

                hitPosition = intersection;
                hitDirection = pathDirection;

                foundDisk = true;
                break;
            }
        }

        previousPosition = currentPosition;
        previousY = currentPosition.y;

        if (
            du < 0.0 &&
            u < 1.0 / D &&
            phi > 0.05
        ) {
            break;
        }
    }

    if (foundDisk) {
        return diskEmission(hitPosition, hitDirection);
    }

    if (captured) {
        return vec3(0.0);
    }

    vec3 result = sky(rayDirection);

    float criticalImpact = 3.0 * sqrt(3.0);

    float photonGlow = exp(
        -pow((impact - criticalImpact) / 0.11, 2.0)
    );

    result += vec3(1.0, 0.66, 0.30) *
        photonGlow * 0.65;

    return result;
}




void main() {

    vec2 screen = (uv - 0.5) * 2.0;
    screen.x *= resolution.x / resolution.y;

    float orbit = time * 0.009;

    float inclination = radians(65.0);

    vec3 cameraPosition = vec3(
        32.0 * sin(orbit) * cos(inclination),
        32.0 * cos(inclination),
        32.0 * cos(orbit) * sin(inclination)
    );

    vec3 forward = normalize(-cameraPosition);

    vec3 right = normalize(
        cross(forward, vec3(0.0, 1.0, 0.0))
    );

    vec3 up = normalize(cross(right, forward));

    float fov = 0.75;

    vec3 rayDirection = normalize(
        forward +
        right * screen.x * fov +
        up * screen.y * fov
    );

    vec3 color = traceRay(cameraPosition, rayDirection);

    float vignette = 1.0 - smoothstep(
        0.55, 1.5, length(screen)
    ) * 0.55;

    color *= vignette;

    float grain = hash21(
        gl_FragCoord.xy + fract(time) * 100.0
    );

    color += (grain - 0.5) * 0.006;

    fragColor = vec4(max(color, vec3(0.0)), 1.0);
}
"""




EXTRACT_SHADER = """
#version 330

uniform sampler2D source;

in vec2 uv;
out vec4 fragColor;

void main() {

    vec3 color = texture(source, uv).rgb;

    float brightness = max(
        color.r,
        max(color.g, color.b)
    );

    float contribution = max(
        brightness - 0.18,
        0.0
    );

    fragColor = vec4(
        color * contribution,
        1.0
    );
}
"""




BLUR_SHADER = """
#version 330

uniform sampler2D source;
uniform vec2 direction;

in vec2 uv;
out vec4 fragColor;

void main() {

    vec3 result = vec3(0.0);

    result += texture(
        source, uv
    ).rgb * 0.227027;

    result += texture(
        source,
        uv + direction * 1.384615
    ).rgb * 0.316216;

    result += texture(
        source,
        uv - direction * 1.384615
    ).rgb * 0.316216;

    result += texture(
        source,
        uv + direction * 3.230769
    ).rgb * 0.070270;

    result += texture(
        source,
        uv - direction * 3.230769
    ).rgb * 0.070270;

    fragColor = vec4(result, 1.0);
}
"""




COMPOSITE_SHADER = """
#version 330

uniform sampler2D scene;
uniform sampler2D bloom;

in vec2 uv;
out vec4 fragColor;

void main() {

    vec3 base = texture(scene, uv).rgb;
    vec3 glow = texture(bloom, uv).rgb;

    // Bloom
    vec3 color = base + glow * 1.5;

    // Filmic tone mapping
    color = color / (1.0 + color * 0.22);

    // Gamma
    color = pow(
        max(color, vec3(0.0)),
        vec3(0.95)
    );

    // Final output
    fragColor = vec4(color, 1.0);
}
"""




def make_quad(ctx):

    vertices = np.array([
        -1.0, -1.0,
         1.0, -1.0,
        -1.0,  1.0,
         1.0,  1.0,
    ], dtype="f4")

    return ctx.buffer(vertices.tobytes())


def make_target(ctx, size):

    texture = ctx.texture(
        size,
        4,
        dtype="f2"
    )

    texture.filter = (
        moderngl.LINEAR,
        moderngl.LINEAR
    )

    texture.repeat_x = False
    texture.repeat_y = False

    framebuffer = ctx.framebuffer(
        color_attachments=[texture]
    )

    return texture, framebuffer



def main():

    pygame.init()

    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_MAJOR_VERSION, 3
    )

    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_MINOR_VERSION, 3
    )

    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_PROFILE_MASK,
        pygame.GL_CONTEXT_PROFILE_CORE
    )

    pygame.display.gl_set_attribute(
        pygame.GL_DOUBLEBUFFER, 1
    )

    info = pygame.display.Info()

    width = info.current_w
    height = info.current_h

    pygame.display.set_mode(
        (width, height),
        pygame.OPENGL |
        pygame.DOUBLEBUF |
        pygame.FULLSCREEN
    )

    pygame.display.set_caption("CRU4DER")

    ctx = moderngl.create_context()

    ctx.disable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.BLEND)



    render_width = max(
        320,
        int(width * RENDER_SCALE)
    )

    render_height = max(
        240,
        int(height * RENDER_SCALE)
    )

    bloom_width = max(
        1,
        int(render_width * BLOOM_SCALE)
    )

    bloom_height = max(
        1,
        int(render_height * BLOOM_SCALE)
    )

    scene_size = (
        render_width,
        render_height
    )

    bloom_size = (
        bloom_width,
        bloom_height
    )



    scene_program = ctx.program(
        vertex_shader=VERTEX_SHADER,
        fragment_shader=SCENE_SHADER
    )

    extract_program = ctx.program(
        vertex_shader=VERTEX_SHADER,
        fragment_shader=EXTRACT_SHADER
    )

    blur_program = ctx.program(
        vertex_shader=VERTEX_SHADER,
        fragment_shader=BLUR_SHADER
    )

    composite_program = ctx.program(
        vertex_shader=VERTEX_SHADER,
        fragment_shader=COMPOSITE_SHADER
    )



    vbo = make_quad(ctx)

    scene_vao = ctx.vertex_array(
        scene_program,
        [(vbo, "2f", "in_position")]
    )

    extract_vao = ctx.vertex_array(
        extract_program,
        [(vbo, "2f", "in_position")]
    )

    blur_vao = ctx.vertex_array(
        blur_program,
        [(vbo, "2f", "in_position")]
    )

    composite_vao = ctx.vertex_array(
        composite_program,
        [(vbo, "2f", "in_position")]
    )



    scene_texture, scene_fbo = make_target(
        ctx,
        scene_size
    )

    bloom_texture, bloom_fbo = make_target(
        ctx,
        bloom_size
    )

    temp_texture, temp_fbo = make_target(
        ctx,
        bloom_size
    )



    scene_program["resolution"].value = (
        float(render_width),
        float(render_height)
    )

    extract_program["source"].value = 0

    blur_program["source"].value = 0

    composite_program["scene"].value = 0
    composite_program["bloom"].value = 1



    clock = pygame.time.Clock()

    start = time.perf_counter()

    running = True



    while running:

        clock.tick(TARGET_FPS)

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

        elapsed = (
            time.perf_counter() - start
        ) % DURATION

        scene_program["time"].value = float(
            elapsed
        )



        scene_fbo.use()

        ctx.viewport = (
            0,
            0,
            render_width,
            render_height
        )

        ctx.clear(
            0.0, 0.0, 0.0, 1.0
        )

        scene_vao.render(
            moderngl.TRIANGLE_STRIP
        )



        bloom_fbo.use()

        ctx.viewport = (
            0,
            0,
            bloom_width,
            bloom_height
        )

        scene_texture.use(0)

        extract_vao.render(
            moderngl.TRIANGLE_STRIP
        )



        temp_fbo.use()

        bloom_texture.use(0)

        blur_program["direction"].value = (
            1.0 / bloom_width,
            0.0
        )

        blur_vao.render(
            moderngl.TRIANGLE_STRIP
        )



        bloom_fbo.use()

        temp_texture.use(0)

        blur_program["direction"].value = (
            0.0,
            1.0 / bloom_height
        )

        blur_vao.render(
            moderngl.TRIANGLE_STRIP
        )


        ctx.screen.use()

        ctx.viewport = (
            0,
            0,
            width,
            height
        )

        scene_texture.use(0)
        bloom_texture.use(1)

        composite_vao.render(
            moderngl.TRIANGLE_STRIP
        )

        pygame.display.flip()

    # ========================================================
    # CLEANUP
    # ========================================================

    scene_vao.release()
    extract_vao.release()
    blur_vao.release()
    composite_vao.release()

    vbo.release()

    scene_program.release()
    extract_program.release()
    blur_program.release()
    composite_program.release()

    scene_texture.release()
    scene_fbo.release()

    bloom_texture.release()
    bloom_fbo.release()

    temp_texture.release()
    temp_fbo.release()

    ctx.release()

    pygame.quit()


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        pygame.quit()

    except Exception:
        pygame.quit()
        raise
