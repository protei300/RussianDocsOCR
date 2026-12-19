import cv2
import numpy as np


def prepare_quality_tiles(image: np.ndarray, canvas_size=(7, 4), window_size: int = 128):
    """Resize ``image`` to ``canvas_size * window_size`` and pack its 128x128 tiles
    in column-major ``(x_step, y_step)`` order for batched Blur/Glare inference.

    Returns ``(batch, coords, tested_rgb)`` where ``batch`` has shape
    ``(cols * rows, window_size, window_size, 3)`` contiguous uint8.
    """
    cols, rows = int(canvas_size[0]), int(canvas_size[1])
    canvas_in_pixels = (cols * window_size, rows * window_size)
    tested_rgb = cv2.cvtColor(cv2.resize(image, canvas_in_pixels), cv2.COLOR_BGR2RGB)
    batch = np.ascontiguousarray(
        tested_rgb.reshape(rows, window_size, cols, window_size, 3)
        .transpose(2, 0, 1, 3, 4)
        .reshape(cols * rows, window_size, window_size, 3)
    )
    coords = [
        ((x_step * window_size, y_step * window_size),
         ((x_step + 1) * window_size, (y_step + 1) * window_size))
        for x_step in range(cols)
        for y_step in range(rows)
    ]
    return batch, coords, tested_rgb


class QualityChecker(object):
    """Checks image quality by analyzing blur amount.

    Attributes:
        model: Blur detection ML model
        canvas_size: Dimensions for image patch sampling
        colors: Set of colors used when annotating

    """

    def __init__(self, init_model, init_canvas_size):
        """Initializes with blur model and canvas size."""
        self.model = init_model
        # canvas size in blocks
        self.canvas_size = init_canvas_size
        # window size must be 128
        self.window_size = 128
        # colors for drawing
        self.colors = {'c_blue': (260, 80, 80), 'c_white': (255, 255, 255), 'c_gray': (160, 160, 160), 'c_gray_f': (96,
                                                                                                                    96,
                                                                                                                    96),
                       'c_red': (255, 0, 0), 'c_redish': (255, 153, 153), 'c_yellow': (255, 255, 0),
                       'c_green': (173, 255, 47)}
        # list of (class, coordinates, confidence)
        self.quality_result_list = []
        # drawn image
        self.tested_image = np.ndarray([])
        self._tested_is_rgb = False

    def _can_batch(self) -> bool:
        return (
            hasattr(self.model, 'inference_model')
            and hasattr(self.model, 'postprocessings')
            and bool(self.model.postprocessings)
            and hasattr(self.model, 'preprocessings')
            and bool(self.model.preprocessings)
            and tuple(self.model.preprocessings[0].image_size[:2]) == (self.window_size, self.window_size)
            and tuple(self.model.preprocessings[0].padding_size) == (0, 0)
        )

    def perform_image(self, image, *, precomputed_tiles=None, prepare_annotation: bool = True):
        """Analyzes image patches and detects blur.

        Samples patches based on canvas_size, runs model
        inference and populates quality_result_list.

        Args:
           image: Input document image (may be None when ``precomputed_tiles`` is supplied)
           precomputed_tiles: Optional ``(batch, coords)`` produced by ``prepare_quality_tiles``
           prepare_annotation: Convert ``tested_image`` back to BGR immediately (only needed
               when callers read ``self.tested_image`` directly without ``annotate_image``)

        """
        self.quality_result_list = []
        can_batch = self._can_batch()

        if precomputed_tiles is not None and can_batch:
            batch, coords = precomputed_tiles
            raw = self.model.inference_model.predict([batch])[0]
            post = self.model.postprocessings[0]
            for idx, box_coords in enumerate(coords):
                result_class, confidence = post(raw[idx:idx + 1])
                self.quality_result_list.append((result_class, box_coords, confidence))
            self._tested_is_rgb = False
            return True

        batch, coords, self.tested_image = prepare_quality_tiles(image, self.canvas_size, self.window_size)
        self._tested_is_rgb = True

        if can_batch:
            raw = self.model.inference_model.predict([batch])[0]
            post = self.model.postprocessings[0]
            for idx, box_coords in enumerate(coords):
                result_class, confidence = post(raw[idx:idx + 1])
                self.quality_result_list.append((result_class, box_coords, confidence))
        else:
            for idx, box_coords in enumerate(coords):
                result = self.model.predict(batch[idx])[0]
                self.quality_result_list.append((result[0], box_coords, result[1]))

        if prepare_annotation:
            self.tested_image = cv2.cvtColor(self.tested_image, cv2.COLOR_RGB2BGR)
            self._tested_is_rgb = False
        return True

    def annotate_image(self, image, *, reuse: bool = False):
        """Annotates image with blur detection results.

        Draws bounding boxes and labels on blurred regions.

        Args:
           image: Input document image
           reuse: Skip re-running inference when ``perform_image`` already ran

        Returns:
           Annotated version of image
        """
        if not reuse or not self.quality_result_list:
            self.perform_image(image, prepare_annotation=True)
        elif self._tested_is_rgb:
            self.tested_image = cv2.cvtColor(self.tested_image, cv2.COLOR_RGB2BGR)
            self._tested_is_rgb = False

        for block in self.quality_result_list:

            cv2.rectangle(self.tested_image, block[1][0], block[1][1], color=self.colors[
                "c_white"], thickness=1)
            result = block[0]
            x = block[1][0][0]
            y = block[1][0][1]

            if result == 'Background':
                cv2.putText(self.tested_image, result, (x + 14, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            self.colors['c_gray']
                            , 2)

            if result == 'Faces':
                cv2.putText(self.tested_image, result, (x + 14, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors[
                    "c_gray_f"], 2)

            if result == 'Blur05' or result == 'Blur5':
                cv2.putText(self.tested_image, result, (x + 14, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors[
                    "c_redish"], 2)

            if result == 'Blur10':
                cv2.putText(self.tested_image, result, (x + 14, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            self.colors["c_red"]
                            , 2)

            if result == 'Blur0' or result == 'NonBlur':
                cv2.putText(self.tested_image, result, (x + 14, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors[
                    "c_white"], 2)

            if result == 'Fingers':
                cv2.putText(self.tested_image, result, (x + 14, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors[
                    "c_yellow"], 2)

            if result == 'Glare':
                cv2.putText(self.tested_image, result, (x + 14, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors[
                    "c_green"], 2)

        return self.tested_image

    def check_image_quality(self, image, *, precomputed_tiles=None):
        """Computes overall quality score based on blur amount.

        Analyzes blur on patches, aggregates scores and
        returns overall document quality metric.

        Args:
           image: Input document image
           precomputed_tiles: Optional ``(batch, coords)`` from ``prepare_quality_tiles``

        Returns:
           Quality score between 0-1
        """
        self.perform_image(image, precomputed_tiles=precomputed_tiles, prepare_annotation=False)
        result_list = []
        for block in self.quality_result_list:
            result = block[0]
            if result == 'Blur5':
                result_list.append(0.5)
            if result == 'Blur10':
                result_list.append(1)
            if result == 'NonBlur':
                result_list.append(0)
        max_level_for_normalization = len(result_list)
        if max_level_for_normalization == 0:
            # No patch was classified as Blur5/Blur10/NonBlur (e.g. a
            # degenerate/untextured input) - no blur evidence either way;
            # default to "sharp" rather than dividing by zero, since flagging
            # a document 'bad' on a classifier miss (not an actual blur
            # signal) would be a false rejection.
            return 1.0
        quality_level = 0
        for block in result_list:
            quality_level += block
        quality_level = 1 - quality_level / max_level_for_normalization
        return quality_level