"""Render presets for the final film, shared by make_final_blend.py and tools/bench_4k.py.
Each: (width, height, max samples, adaptive noise threshold).  Everything else is in apply()."""
PRESETS = {
    # name      w     h     max spp  threshold
    'Q':      (3840, 2160, 64, 0.020),     # quality
    'B':      (3840, 2160, 32, 0.030),     # balanced
    'F':      (3840, 2160, 16, 0.050),     # fast
    'OLD4K':  (3840, 2160, 128, 0.012),    # the v12 '4k' preset, for comparison (with its old light paths)
    'HD':     (1920, 1080, 96, 0.015),     # the v12 'final' 1080p preset
}

def apply(sc, name, old_paths=False):
    w, h, spp, thr = PRESETS[name]
    cy = sc.cycles
    sc.render.engine = 'CYCLES'
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    cy.samples = spp
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = thr
    cy.adaptive_min_samples = 0                      # automatic
    cy.use_denoising = True
    try:
        cy.denoiser = 'OPENIMAGEDENOISE'
        cy.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        cy.denoising_prefilter = 'ACCURATE'
        cy.denoising_use_gpu = True
    except Exception:
        pass
    try: cy.denoising_quality = 'HIGH'
    except Exception: pass
    if old_paths or name in ('OLD4K', 'HD'):
        cy.max_bounces = 6; cy.diffuse_bounces = 3; cy.glossy_bounces = 3
        cy.transmission_bounces = 6; cy.transparent_max_bounces = 8
        cy.sample_clamp_indirect = 6.0; cy.blur_glossy = 1.0
    else:
        # a tabletop under a sun and a room: two diffuse bounces carry nearly all of the bounce light;
        # a lower clamp takes out the fireflies that flicker frame to frame
        cy.max_bounces = 4; cy.diffuse_bounces = 2; cy.glossy_bounces = 2
        cy.transmission_bounces = 4; cy.transparent_max_bounces = 8
        cy.sample_clamp_indirect = 4.0; cy.blur_glossy = 1.0
    cy.volume_bounces = 0
    cy.caustics_reflective = False; cy.caustics_refractive = False
    try: cy.use_light_tree = True
    except Exception: pass
    try: cy.volume_biased = True
    except Exception: pass
    cy.use_animated_seed = False                     # a fixed noise pattern: what noise is left does not crawl
    cy.seed = 0
    try:
        cy.use_auto_tile = True; cy.tile_size = 2048
    except Exception: pass
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.35
    sc.render.motion_blur_position = 'START'
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.image_settings.color_depth = '8'
    sc.render.image_settings.compression = 15
