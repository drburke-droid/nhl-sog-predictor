import bpy
sc = bpy.context.scene; r = sc.render; cy = sc.cycles
print('VERIFY res %dx%d %d%% fps %d frames %d-%d' % (r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps, sc.frame_start, sc.frame_end))
print('VERIFY engine %s device %s samples %d denoise %s denoiser %s' % (r.engine, cy.device, cy.samples, cy.use_denoising, cy.denoiser))
print('VERIFY motion_blur %s view %s look %s' % (r.use_motion_blur, sc.view_settings.view_transform, sc.view_settings.look))
print('VERIFY out %s overwrite %s placeholder %s format %s' % (r.filepath, r.use_overwrite, r.use_placeholder, r.image_settings.file_format))
print('VERIFY camera %s objects %d' % (sc.camera.name if sc.camera else None, len(bpy.data.objects)))
imgs = [(i.name, bool(i.packed_file)) for i in bpy.data.images if i.source == 'FILE']
fonts = [(f.name, bool(f.packed_file)) for f in bpy.data.fonts if f.filepath and f.filepath != '<builtin>']
print('VERIFY images', imgs); print('VERIFY fonts', fonts)
