"""Quality checks: glare, blur, print and screen spoofing."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from ..pipeline_modules.blur_detector.quality import prepare_quality_tiles
from .pages import is_spread_doctype


class QualityStage:
    """Pipeline methods: quality checks: glare, blur, print and screen spoofing.

    A part of Pipeline, not usable on its own: the methods read the
    models and the results that Pipeline.__init__ and process_img set up.
    """

    def _glare(self, img):
        """Check for glare quality"""
        qual, coef = self.glare.predict(img)[self.glare.model_name]
        self.results._meta_results['Quality']['Glare'] = qual
        self.results._meta_results.setdefault('QualityScores', {})['Glare'] = float(coef)
        return qual

    def _blur(self, img):
        """Check for blur quality."""
        qual, coef = self.blur.predict(img)[self.blur.model_name]
        self.results._meta_results['Quality']['Blur'] = qual
        self.results._meta_results.setdefault('QualityScores', {})['Blur'] = float(coef)
        return qual

    def _print_spoofing(self, img):
        """Check for print spoofing."""
        qual, coef = self.print_spoofing.predict(img)[self.print_spoofing.model_name]
        self.results._meta_results['Quality']['PrintSpoofing'] = qual
        self.results._meta_results.setdefault('QualityScores', {})['PrintSpoofing'] = float(coef)
        return qual

    def _lcd_spoofing(self, img):
        """Check for LCD spoofing."""
        qual, coef = self.lcd_spoofing.predict(img)[self.lcd_spoofing.model_name]
        self.results._meta_results['Quality']['LCDSpoofing'] = qual
        self.results._meta_results.setdefault('QualityScores', {})['LCDSpoofing'] = float(coef)
        return qual

    def _run_quality_net(self, img):
        """Run QualityNet v2 on rectified document RGB image."""
        return self.quality_net.predict(img)

    def _quality_and_borders_parallel(self, img):
        """Run the 4 quality checks and border detection concurrently.

        All five take the same (rotated) image and are mutually independent
        (different models/sessions, no shared mutable state in the
        preprocessing/inference/postprocessing layers - verified by code
        review, see docs/progress-log.md). Only used when low_quality=True:
        with low_quality=False the quality verdict must be known BEFORE
        deciding whether to run the heavier border detector at all, which
        needs the original sequential order (see process_img).

        Every `self.results` write happens here, on the main thread, after
        gathering all futures - concurrent writes into the shared
        meta_results dict (particularly _doc_detector's top-level `|` rebind)
        are not safe to do from worker threads.
        """
        max_pages = 2 if is_spread_doctype(self.results.doctype) else 1

        def timed(fn, *args, **kwargs):
            t0 = perf_counter()
            r = fn(*args, **kwargs)
            return r, round(perf_counter() - t0, 4)

        group_start = perf_counter()
        # Share the 896x512 resize + RGB->BGR flip + 28-tile packing between Glare and Blur
        # when both expose ``predict_from_tiles`` (real modules; unit-test stubs keep ``predict``).
        shared_tiles = None
        if (
            isinstance(img, np.ndarray)
            and hasattr(self.glare, 'predict_from_tiles')
            and hasattr(self.blur, 'predict_from_tiles')
        ):
            tiles_batch, tiles_coords, _ = prepare_quality_tiles(img)
            shared_tiles = (tiles_batch, tiles_coords)

        def submit_all(pool):
            if shared_tiles is not None:
                tb, tc = shared_tiles
                fg = pool.submit(timed, self.glare.predict_from_tiles, tb, tc, img)
                fb = pool.submit(timed, self.blur.predict_from_tiles, tb, tc, img)
            else:
                fg = pool.submit(timed, self.glare.predict, img)
                fb = pool.submit(timed, self.blur.predict, img)
            fp = pool.submit(timed, self.print_spoofing.predict, img)
            fl = pool.submit(timed, self.lcd_spoofing.predict, img)
            fd = pool.submit(timed, self.doc_detector.predict_transform, img,
                             stack='auto', max_pages=max_pages)
            return fg.result(), fb.result(), fp.result(), fl.result(), fd.result()

        ex = self._executor() if hasattr(self, '_executor') else None
        if ex is not None:
            (glare_res, t_glare), (blur_res, t_blur), (print_res, t_print), \
                (lcd_res, t_lcd), (det_res, t_det) = submit_all(ex)
        else:
            with ThreadPoolExecutor(max_workers=5) as local_ex:
                (glare_res, t_glare), (blur_res, t_blur), (print_res, t_print), \
                    (lcd_res, t_lcd), (det_res, t_det) = submit_all(local_ex)
        group_elapsed = perf_counter() - group_start

        self.results._meta_results['Quality']['Glare'] = glare_res[self.glare.model_name][0]
        self.results._meta_results['Quality']['Blur'] = blur_res[self.blur.model_name][0]
        self.results._meta_results['Quality']['PrintSpoofing'] = print_res[self.print_spoofing.model_name][0]
        self.results._meta_results['Quality']['LCDSpoofing'] = lcd_res[self.lcd_spoofing.model_name][0]
        scores = self.results._meta_results.setdefault('QualityScores', {})
        scores['Glare'] = float(glare_res[self.glare.model_name][1])
        scores['Blur'] = float(blur_res[self.blur.model_name][1])
        scores['PrintSpoofing'] = float(print_res[self.print_spoofing.model_name][1])
        scores['LCDSpoofing'] = float(lcd_res[self.lcd_spoofing.model_name][1])
        self.results._meta_results = self.results._meta_results | det_res

        # these five overlap in time, so only the group's own elapsed time may
        # count towards timings['total'] - the per-stage numbers stay for detail
        self.results.add_concurrent_group(
            '_quality_and_borders', group_elapsed,
            {
                '_glare': t_glare, '_blur': t_blur, '_print_spoofing': t_print,
                '_lcd_spoofing': t_lcd, '_doc_detector': t_det,
            },
        )
