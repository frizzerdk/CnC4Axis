#version 330

uniform vec3 light_dir;
uniform vec3 light_color;
uniform vec3 object_color;
uniform vec3 camera_pos;
uniform float alpha;

in vec3 v_normal;
in vec3 v_position;

out vec4 frag_color;

void main() {
    vec3 norm = normalize(v_normal);

    // Ambient
    float ambient_strength = 0.15;
    vec3 ambient = ambient_strength * light_color;

    // Diffuse
    float diff = max(dot(norm, normalize(light_dir)), 0.0);
    vec3 diffuse = diff * light_color;

    // Back-face diffuse (softer lighting on back faces)
    float back_diff = max(dot(-norm, normalize(light_dir)), 0.0) * 0.3;
    vec3 back_diffuse = back_diff * light_color;

    // Specular
    vec3 view_dir = normalize(camera_pos - v_position);
    vec3 reflect_dir = reflect(-normalize(light_dir), norm);
    float spec = pow(max(dot(view_dir, reflect_dir), 0.0), 32.0);
    vec3 specular = 0.5 * spec * light_color;

    vec3 result = (ambient + diffuse + back_diffuse + specular) * object_color;
    frag_color = vec4(result, alpha);
}
