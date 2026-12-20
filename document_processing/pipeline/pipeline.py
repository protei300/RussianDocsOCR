from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from time import perf_counter
from typing import List, Optional, Union

import cv2
import numpy as np

from ..config import resolve_model_dir
from ..geometry import Chain, Offset, QuarterTurns, Scale
from ..pipeline_modules import (AddressLinesDetector, AddressTextKindClassifier, Blur,
                                DocDeskewer, DocDetector, DocTypeAngles, DocumentDetector,
                                Glare, LCDSpoofing, OCRCyrillic, OCRLatin, PageRegistrar,
                                PrintSpoofing, QualityNet, RegistrationStamps, TextFieldsDetector,
                                WordsDetector)
from ..pipeline_modules.page_registration.geometry import PageGeometry
# The stages of Pipeline, one module each; Pipeline below is the orchestrator
# (construction, process_img / process_frame, _process_document) and inherits
# the stage methods from these.
from ..authenticity import (DEFAULT_AUTHENTICITY_MODE, cross_check_dl_sides,
                            decode_birthcert_qr, decode_dl_pdf417,
                            evaluate_authenticity, merge_authenticity_check,
                            normalize_authenticity_mode)
from ..validation.fields import family as _doc_family
from ..validation.fields import field_checks
from .date_fields import DateFieldsStage
from .documents import DocumentsStage, pair_sides
from .fields import FieldsStage
from .input_guard import validate_encoded_header, validate_image_array
from .mrz_reading import MrzReadingStage
from .pages import PagesStage, _segments_payload, is_spread_doctype
from .quality import QualityStage
from .quality_gate import (DEFAULT_QUALITY_GATE_MODE, apply_field_glare_check,
                           evaluate_quality_gate, normalize_quality_gate_mode)
from .reading import ReadingStage
from .stamps import StampsStage
# The options, the results and pair_sides used to live in this module, and the
# tests, the service and the conformance tools import them from here.
from .documents import PAIRED_SIDES  # noqa: F401
from .options import (OCROptionsBIRTHCERT, OCROptionsClass, OCROptionsDL,  # noqa: F401
                      OCROptionsEXTPassport, OCROptionsINTPASSPORTADDR,
                      OCROptionsINTPassport, OCROptionsMigrationCard,
                      OCROptionsSNILS, OCROptionsSTS)
from .results import PipelineResults


def _resolve_device(device):
    """Resolve the inference device.

    ``None`` -> auto: 'gpu' when onnxruntime reports a CUDA provider, else 'cpu'.
    An explicit 'cpu'/'gpu' is returned unchanged.
    """
    if device is not None:
        return device
    try:
        import onnxruntime as ort
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            return 'gpu'
    except Exception:
        pass
    return 'cpu'


_UNSET = object()


def _lazy_module_property(slot: str, factory_key: str):
    """Transparent thread-safe lazy loader for rarely used Pipeline modules.

    Supports direct assignment (including on ``Pipeline.__new__(Pipeline)`` stubs
    used in unit tests) and zero-cost eager mode when ``lazy_load=False``.
    """
    def getter(self):
        val = self.__dict__.get(slot, _UNSET)
        if val is not _UNSET:
            return val
        factories = self.__dict__.get('_lazy_factories')
        if not factories or factory_key not in factories:
            return None
        lock = self.__dict__.get('_lazy_lock')
        if lock is None:
            val = factories[factory_key]()
            self.__dict__[slot] = val
            return val
        with lock:
            val = self.__dict__.get(slot, _UNSET)
            if val is _UNSET:
                val = factories[factory_key]()
                self.__dict__[slot] = val
            return val

    def setter(self, value):
        self.__dict__[slot] = value

    return property(getter, setter)


class Pipeline(DocumentsStage, QualityStage, PagesStage, FieldsStage, MrzReadingStage,
               ReadingStage, StampsStage, DateFieldsStage):
    """Pipeline for OCR processing of documents.

    Performs steps of pre-processing, text detection and OCR
    to extract text from documents.
    """

    migration_fields = _lazy_module_property('_migration_fields_val', 'migration_fields')
    address_lines = _lazy_module_property('_address_lines_val', 'address_lines')
    address_textkind = _lazy_module_property('_address_textkind_val', 'address_textkind')
    registration_stamps = _lazy_module_property('_registration_stamps_val', 'registration_stamps')
    page_registrar = _lazy_module_property('_page_registrar_val', 'page_registrar')

    def __init__(self, model_format='ONNX', device=None, ocr='accurate', verbose=False,
                 ocr_gpu_batch=False, page_registration=True, page_geometry=False,
                 detect_documents=True, card_registration=True, migration_models=None,
                 lazy_load=True):
        """
        Initialize pipeline.

        Args:
            model_format (str): Format of models to use - ONNX, OpenVINO etc.
            device (str): Device for model inference - 'cpu' or 'gpu'. When None
                (default) it is auto-detected: 'gpu' if a CUDA provider is
                available, otherwise 'cpu'. Applies to the detector models;
                see `ocr_gpu_batch` for how it affects the OCR engines.
            ocr (str): OCR engine selection.
                'accurate' (default) - v2 MobileNetV4 models (best quality);
                'fast'               - v2 EdgeNext models (faster, slightly lower).
            verbose (bool): Whether to print debug information.
            ocr_gpu_batch (bool): EXPERIMENTAL, default False. The OCR engines
                are dynamic-width models; on a CUDA provider, running them one
                word at a time (as the pipeline naturally produces them) forces
                a graph recompile per distinct width and is measured 400-3700x
                SLOWER than CPU - not a viable combination. So by default, when
                device=='gpu', the OCR engines run on CPU regardless of
                `device` (detectors still use GPU) - this default combination is
                bit-exact and, on real documents, measured *faster* overall
                than pure CPU (GPU detectors + CPU OCR).
                Passing ocr_gpu_batch=True instead batches a document's words
                into a small number of fixed-shape padded batches per engine
                call (see pipeline_modules/ocr_batch.py for why the shapes
                must be few and fixed, not dynamic). After a brief per-process
                warmup (the first few *different* documents - cold calls can
                take seconds), this reaches ~100-250ms per engine call, faster
                than the CPU-only default - but at a measured, non-zero
                accuracy cost from a width-wise global-pooling component in
                the v2 backbones (Squeeze-and-Excitation-like): on 14 real
                mixed documents, 5.4% of OCR fields differ from the CPU-exact
                baseline for 'accurate', 14.1% for 'fast'. Only enable after
                validating this tradeoff on your own documents/traffic.
            page_geometry (bool): default False. Template-free page geometry for
                EVERY document type: each Borders page is re-cut from a quad of
                straight lines fitted to its contour (robust to a thumb or a
                side clipped by the frame), straightened by its own lines and
                text-line profiles and unbent by their local tilt
                (pipeline_modules/page_registration/geometry.py). Same output
                convention as the Borders path (page at its own size, 1 %
                cushion). When page_registration also rebuilt the canvas of an
                internal passport, that result stands and this step is skipped.
            page_registration (bool): default True (since 2026-09-17; opt-in
                before that - pass False for the plain Borders canvas). Locate the two pages of an
                internal passport (INTPASSPORT_*) by aligning their printed blank
                to canonical templates (pipeline_modules/page_registration) and
                rebuild the canvas from them; the page geometry comes from the
                agreeing Borders quad where there is one and from the template
                homography where Borders found nothing. Each page
                comes out in the fixed canonical layout (1000x704 plus a 3%
                cushion, scaled down as one when the photo has fewer pixels -
                a page is never upsampled) and the spread is stacked at one
                scale; pages the templates cannot find fall back to their
                Borders quad, and when nothing is found the Borders canvas is
                kept unchanged. Measured on 136 photos (docs/progress-log.md):
                fixes the flat-scan failure where Borders takes the white
                scanner lid for the document, the per-page scale mismatch and
                most residual keystone, at +0.5-0.9 s CPU per document.
                Opt-in because the canvas pixels change: the conformance
                goldens and the language ports are pinned to the Borders
                canvas until they carry the same module.
            detect_documents (bool): default True (decision #142, 2026-10-01).
                Find the documents in the frame first (DocumentDetector), then
                run everything else - type, borders, fields, reading - on the
                crop of one document, cut from the image at its full
                resolution. process_img reads the largest document found;
                process_frame reads every one. The whole frame misleads the
                type classifier whenever the document is a small part of it:
                on a client's scans a driving licence on an A4 sheet was typed
                from the frame in 50 % of cases and from its crop in 99 %
                (docs/progress-log.md, 2026-09-29). With no document found -
                or False here - the whole frame is read as before.
            card_registration (bool): default True. Straighten a vehicle
                registration certificate (STS_*) by its printed blank instead of
                its Borders quad, which on a card in a sleeve is the sleeve's
                edge (see _register_card). Runs under page_registration: False
                there switches this off too.
            migration_models (str or Path): Override the installed migration bundle
                (`models/MigrationPipeline`). The bundle is a directory
                with DocTypeAngles/ONNX/model.json (including the card/angle
                head) and MigrationTextFields/ONNX/model.json. When supplied,
                it can also override the DocDetect and Borders configs.
        """
        self.card_registration = card_registration
        device = _resolve_device(device)
        self.device = device
        self.model_format = model_format
        if ocr == 'legacy':
            raise ValueError(
                "ocr='legacy' was removed: the original rus/eng+nums models and the "
                "CTC beam-search/regex path are gone. Use 'accurate' (default) or 'fast'."
            )
        if ocr not in ('accurate', 'fast'):
            raise ValueError("ocr must be one of 'accurate', 'fast'")
        self.ocr_mode = ocr
        self.ocr_gpu_batch = bool(ocr_gpu_batch)

        # Viable device for the OCR engines specifically (see ocr_gpu_batch
        # docstring above): on GPU they are only viable batched (opt-in), so
        # they fall back to CPU here unless the user explicitly asked for the
        # batched GPU path. Detectors below always use the requested `device`.
        if device == 'gpu' and not self.ocr_gpu_batch:
            self.ocr_device = 'cpu'
        else:
            self.ocr_device = device

        # `model_format` is the public knob and answers two separate questions:
        # which artifact to load, and which runtime to run it on. Every model
        # ships exactly one artifact (.onnx) - OpenVINO reads it directly - so
        # 'OpenVINO' selects a runtime, not a different set of weights. Keeping
        # these apart is what stops a per-format config from drifting out of
        # sync with the deployed model (that bug hit Borders, TextFields and
        # DocTypeAngles at once; see docs/progress-log.md).
        if model_format == 'OpenVINO':
            artifact, runtime = 'ONNX', 'OpenVINO'
        else:
            artifact, runtime = model_format, None

        if migration_models is False:
            candidate = None
        elif migration_models is not None:
            candidate = Path(migration_models)
        elif artifact == 'ONNX':
            installed = resolve_model_dir('MigrationPipeline')
            has_bundle = (installed / 'DocTypeAngles' / artifact / 'model.json').is_file()
            candidate = installed if has_bundle else None
        else:
            candidate = None

        def config_for(name, *, required=False):
            if candidate is None:
                return {}
            config = candidate / name / artifact / 'model.json'
            if not config.is_file():
                if required or config.parent.parent.exists():
                    raise FileNotFoundError(config)
                return {}
            return {'model_config': config}

        self._lazy_lock = threading.Lock()
        self._lazy_factories = {}
        self.lazy_load = bool(lazy_load)

        self.document_detector = None
        if detect_documents:
            doc_config = config_for('DocDetect')
            try:
                self.document_detector = DocumentDetector(model_format=artifact, device=device,
                                                          verbose=verbose, runtime=runtime, **doc_config)
            except FileNotFoundError:
                if doc_config:
                    raise
                # A weight set of models-v8 or older has no DocDetect: read the whole
                # frame as before rather than refuse to start.
                print("[!] DocumentDetector weights not found (models/DocDetect): reading whole "
                      "frames. Run scripts/fetch_models.py for a weight set that has them.")
        self.doctype_angles = DocTypeAngles(model_format=artifact, device=device, verbose=verbose,
                                            runtime=runtime, **config_for('DocTypeAngles', required=True))
        self.doc_detector = DocDetector(model_format=artifact, device=device, verbose=verbose,
                                        runtime=runtime, **config_for('Borders'))
        self.text_fields = TextFieldsDetector(model_format=artifact, device=device, verbose=verbose,
                                              runtime=runtime)

        # Rarely used route-specific modules (MIGRATIONCARD_ALL, INTPASSPORTADDR,
        # INTPASSPORT template registrar): validate config presence eagerly so
        # misconfiguration still raises in __init__, but defer heavy ONNX session
        # creation / SIFT template indexing until first use when lazy_load=True.
        if candidate is not None:
            if self.doctype_angles.migration_threshold is None:
                raise ValueError('The candidate DocTypeAngles config must enable its migration output')
            mig_cfg = config_for('MigrationTextFields', required=True)
            if self.lazy_load:
                self._lazy_factories['migration_fields'] = (
                    lambda cfg=mig_cfg: TextFieldsDetector(
                        model_format=artifact, device=device, verbose=verbose,
                        runtime=runtime, **cfg
                    )
                )
            else:
                self.migration_fields = TextFieldsDetector(
                    model_format=artifact, device=device, verbose=verbose,
                    runtime=runtime, **mig_cfg
                )
        else:
            self.migration_fields = None

        # The OCR family never compiled under OpenVINO, so it stays on
        # onnxruntime regardless of the requested runtime.
        ocr_format = artifact
        # oriented (rotated) address-line detector for the INTPASSPORTADDR page
        if self.lazy_load:
            self._lazy_factories['address_lines'] = (
                lambda: AddressLinesDetector(model_format=ocr_format, device=device, verbose=verbose)
            )
            self._lazy_factories['address_textkind'] = (
                lambda: AddressTextKindClassifier(model_format=ocr_format, device=device, verbose=verbose)
            )
        else:
            self.address_lines = AddressLinesDetector(model_format=ocr_format, device=device, verbose=verbose)
            self.address_textkind = AddressTextKindClassifier(model_format=ocr_format, device=device, verbose=verbose)

        # registration stamps on the same page (issue #27): which address lines
        # belong to which stamp
        stamps_cfg = resolve_model_dir('RegistrationStamps').joinpath(ocr_format, 'model.json')
        if not stamps_cfg.is_file():
            self.registration_stamps = None
            print("[!] RegistrationStamps weights not found (models/RegistrationStamps): the "
                  "registration page is read without stamps. Run scripts/fetch_models.py for a "
                  "weight set that has them.")
        elif self.lazy_load:
            self._lazy_factories['registration_stamps'] = (
                lambda: RegistrationStamps(model_format=ocr_format, device=device, verbose=verbose)
            )
        else:
            self.registration_stamps = RegistrationStamps(model_format=ocr_format, device=device,
                                                          verbose=verbose)
        self.words_detector = WordsDetector(model_format=artifact, device=device, verbose=verbose,
                                            runtime=runtime)

        # OCR engines - the Cyrillic and Latin engines used by _ocr/_route_word_ocr.
        # Note: these load on self.ocr_device, not necessarily `device` (see above).
        self.ocr_cyr = OCRCyrillic(tier=ocr, model_format=ocr_format, device=self.ocr_device,
                                   verbose=verbose)
        self.ocr_lat = OCRLatin(tier=ocr, model_format=ocr_format, device=self.ocr_device,
                                verbose=verbose)
        # NOTE: pipeline_modules/ocr_batch.py::warmup_ladder() exists to
        # pre-warm every (width, count) shape the batched path could ever
        # produce, but is NOT called automatically here - measured to cost
        # 15-90+ seconds (large batch x width combos take up to ~7s EACH)
        # and, even after paying that cost, real documents were still
        # observed slow on already-warmed shapes. Left as an opt-in
        # experiment for callers who want to try it themselves; see its
        # docstring and docs/progress-log.md before using it.

        # Quality models are tiny (~0.39M params) and execute concurrently with
        # Borders (yolo11s-seg) inside _quality_and_borders_parallel. Capping
        # them to 1 intra-op thread on CPU prevents 5xN thread oversubscription
        # so they hide cleanly behind Borders without slowing it down.
        qual_threads = 1 if device == 'cpu' else None
        self.lcd_spoofing = LCDSpoofing(model_format=artifact, device=device, verbose=verbose,
                                        runtime=runtime, intra_op_num_threads=qual_threads)
        self.print_spoofing = PrintSpoofing(model_format=artifact, device=device, verbose=verbose,
                                            runtime=runtime, intra_op_num_threads=qual_threads)
        self.glare = Glare(model_format=artifact, device=device, verbose=verbose, runtime=runtime,
                           intra_op_num_threads=qual_threads)
        self.blur = Blur(model_format=artifact, device=device, verbose=verbose, runtime=runtime,
                         intra_op_num_threads=qual_threads)
        # QualityNet v2 (0.82 MB aspect-preserving blur+glare ONNX): primary signal for
        # Layer B quality_gate; falls back gracefully to quality_physics.py if absent.
        qn_path = resolve_model_dir('QualityNet') / 'ONNX' / 'model.onnx'
        if qn_path.is_file():
            self.quality_net = QualityNet(model_path=qn_path, device=device, verbose=verbose,
                                          intra_op_num_threads=2 if device == 'cpu' else None)
        else:
            self.quality_net = None
        # residual-tilt correction after perspective fix (projection-profile based).
        # min_angle=2.0: skip small/noisy estimates (handwriting has irregular
        # baselines that yield spurious ~1-2deg) and only fix real tilts.
        self.deskewer = DocDeskewer(angle_range=10.0, angle_steps=101, min_angle=2.0, scale=0.4)
        # template-based page rectification for internal passports (see
        # the page_registration docstring above); loads ~1 MB of templates.
        self._page_registration_enabled = bool(page_registration)
        if not page_registration:
            self.page_registrar = None
        elif self.lazy_load:
            self._lazy_factories['page_registrar'] = PageRegistrar
        else:
            self.page_registrar = PageRegistrar()
        # template-free geometry for every document type (opt-in, see the
        # page_geometry docstring above); no weights, nothing to load
        self.page_geometry = PageGeometry() if page_geometry else None
        # An instance from the start - the same kind of object _process_document
        # puts here for each document (OCROptionsClass.make_options).
        self.ocr_options = OCROptionsClass()

        # Optional per-stage instrumentation, off by default. Used only by the
        # cross-language conformance harness (conformance/) to localise where a
        # port of this library first diverges. See pipeline/probe.py; when None
        # every emission site costs a single attribute test.
        self.probe = None
        self._pool: Optional[ThreadPoolExecutor] = None

    def _has_page_registrar(self) -> bool:
        """True if page_registration is enabled without triggering lazy PageRegistrar load."""
        val = self.__dict__.get('_page_registrar_val', _UNSET)
        if val is not _UNSET:
            return val is not None
        return bool(self.__dict__.get('_page_registration_enabled', False))

    def _page_registrar_line_refine(self) -> bool:
        """True if page_registrar has line_refine enabled (without forcing lazy load on STS)."""
        val = self.__dict__.get('_page_registrar_val', _UNSET)
        if val is not _UNSET:
            return bool(val is not None and getattr(val, 'line_refine', False))
        return bool(self.__dict__.get('_page_registration_enabled', False))

    def _executor(self) -> ThreadPoolExecutor:
        pool = getattr(self, '_pool', None)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=8)
            self._pool = pool
        return pool

    def close(self) -> None:
        """Release the reusable worker thread pool."""
        pool = getattr(self, '_pool', None)
        if pool is not None:
            self._pool = None
            pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        pool = getattr(self, '_pool', None)
        if pool is not None:
            self._pool = None
            pool.shutdown(wait=False)

    def _emit(self, name: str, payload) -> None:
        """Hand one intermediate value to the probe, if one is attached.

        Payloads are passed by REFERENCE and must already exist — never compute
        anything for the probe's benefit, or the instrumentation would change the
        cost of the code it is instrumenting. A sink that keeps a payload is
        responsible for copying it.
        """
        if self.probe is not None:
            self.probe.emit(name, payload)

    def warmup(self, img_path: Union[Path, str, np.ndarray] = None) -> None:
        """Explicitly warm up the pipeline before serving real traffic/benchmarks.

        Each model's ONNX session is already warmed once at construction time
        (see ``ModelInference.__load_onnx``) with a synthetic tensor at its
        declared input shape - this primes CUDA graph/kernel selection so the
        first call on GPU isn't the one paying that cost (verified: the first
        ``process_img()`` call right after ``Pipeline()`` construction is not
        meaningfully slower than later ones).

        This method additionally exercises the FULL call chain end-to-end
        (Python-level pre/postprocessing, OpenCV, deskew, word-splitting, OCR
        routing) on a real image, which the per-model synthetic warmup above
        cannot reach on its own. Call this explicitly before starting a timed
        benchmark or a serving loop, instead of relying on the first few
        documents of real traffic to happen to warm things up (or - as this
        codebase's own benchmark scripts used to do inconsistently - an ad-hoc
        "process a couple of documents and discard the result" loop before
        every timed run).

        Args:
            img_path: A real document image to run through ``process_img()``
                once (result discarded). If omitted, only the doctype/quality
                stages get exercised - a synthetic non-document image
                classifies as ``'NONE'`` and short-circuits before the
                border/field/OCR stages, so there is no synthetic default
                that warms everything; pass a real sample for a full warmup.
        """
        if img_path is None:
            img_path = np.full((900, 1400, 3), 200, dtype=np.uint8)
        elif isinstance(img_path, (Path, str)) and not Path(img_path).exists():
            raise FileNotFoundError(img_path)
        saved_probe = self.probe
        self.probe = None
        try:
            self.process_img(img_path)
        except Exception as e:
            print(f"[!] Pipeline.warmup() encountered an error (non-fatal): {e!r}")
        finally:
            self.probe = saved_probe
            self._start_document()

    def process_img(
            self,
            img_path: Union[Path, str, np.ndarray],
            ocr=True,
            get_doc_borders=True,
            find_text_fields=True,
            check_quality=True,
            low_quality=True,
            docconf=0.5,
            img_size=1500,
            quality_gate: str = DEFAULT_QUALITY_GATE_MODE,
            authenticity: str = DEFAULT_AUTHENTICITY_MODE,

        ) -> PipelineResults:
        """
        Main pipeline processing method.

        Args:
            img_path: Path to input image.
            ocr: Whether to perform OCR.
            get_doc_borders: Whether to detect document borders.
            find_text_fields: Whether to detect text fields.
            check_quality: Whether to check image quality.
            low_quality: Whether to process low quality images.
            docconf: Minimum doc confidence threshold.
            img_size: Resize image to this size for processing.
            quality_gate: Layer B suitability gate mode: ``'warn'`` (default,
                attaches ``results.quality_gate`` and continues through OCR),
                ``'reject'`` (stops before Fields/OCR when ``status == 'reject'``),
                or ``'off'`` (skipped).
            authenticity: Stage 1 document authenticity & consistency mode:
                ``'warn'`` (default, attaches ``results.authenticity``) or
                ``'off'`` (skipped).

        Returns:
            PipelineResults with extracted information. With documents found in
            the frame it describes the largest one (``results.documents`` lists
            all of them, ``results.document_index`` is the one read); use
            ``process_frame`` to read every document.
        """
        quality_gate = normalize_quality_gate_mode(quality_gate)
        authenticity = normalize_authenticity_mode(authenticity)
        options = dict(ocr=ocr, get_doc_borders=get_doc_borders, find_text_fields=find_text_fields,
                       check_quality=check_quality, low_quality=low_quality, docconf=docconf,
                       quality_gate=quality_gate, authenticity=authenticity)
        self._start_document()
        frame = self._load_image(img_path)
        documents = self._find_documents(frame, img_size)
        return self._read_document(frame, documents, 0 if documents else None, img_size, options)

    def process_frame(
            self,
            img_path: Union[Path, str, np.ndarray],
            ocr=True,
            get_doc_borders=True,
            find_text_fields=True,
            check_quality=True,
            low_quality=True,
            docconf=0.5,
            img_size=1500,
            quality_gate: str = DEFAULT_QUALITY_GATE_MODE,
            authenticity: str = DEFAULT_AUTHENTICITY_MODE,
    ) -> List[PipelineResults]:
        """Read EVERY document in the frame (issue #26), not only the largest.

        Same arguments as process_img. Returns one PipelineResults per document,
        largest first; with no document found, a one-element list holding the
        whole-frame reading, exactly what process_img returns. Two sides of one
        document lying in the same frame are paired by the number printed on
        both (see PAIRED_SIDES): ``results.paired_with`` is the index of the
        other side in the returned list.

        Each element is a separate PipelineResults object, so the list stays
        valid after the call - but the pipeline is still not thread-safe (see
        PipelineResults.meta_results).
        """
        quality_gate = normalize_quality_gate_mode(quality_gate)
        authenticity = normalize_authenticity_mode(authenticity)
        options = dict(ocr=ocr, get_doc_borders=get_doc_borders, find_text_fields=find_text_fields,
                       check_quality=check_quality, low_quality=low_quality, docconf=docconf,
                       quality_gate=quality_gate, authenticity=authenticity)
        self._start_document()
        frame = self._load_image(img_path)
        documents = self._find_documents(frame, img_size)
        if not documents:
            return [self._read_document(frame, documents, None, img_size, options)]
        out = []
        for index in range(len(documents)):
            if index:
                self._start_document(self.results._meta_results.get('image_path'))
            out.append(self._read_document(frame, documents, index, img_size, options))
        pair_sides(out)
        if authenticity != 'off':
            self._cross_check_paired_sides(out)
        return out

    def _process_document(self, img, ocr=True, get_doc_borders=True, find_text_fields=True,
                          check_quality=True, low_quality=True, docconf=0.5,
                          quality_gate: str = DEFAULT_QUALITY_GATE_MODE,
                          authenticity: str = DEFAULT_AUTHENTICITY_MODE) -> PipelineResults:
        """Everything after the image is prepared: type, borders, fields, reading."""
        self._emit('prepare', img)

        # unified doctype + angle classification, then rotate upright
        self._model_call(self._doctype_angle, img)
        img = self.results.rotated_image
        self._canvas(self.results._meta_results['Angle90']['geometry'])
        # Assembled from the three places the pipeline actually stores this, not read
        # from a single key: _doctype_angle spreads the module's payload across
        # meta_results['DocType'], meta_results['Quality']['DocConf'] and
        # meta_results['Angle90'] (see its docstring - those key names are the public
        # PipelineResults contract). An earlier version of this emission looked for a
        # non-existent 'DocTypeAngles' key and silently emitted None; the golden
        # recorded null, and null == null passed. Caught when the Go port produced a
        # real value and had nothing to be compared against.
        _angle90 = self.results._meta_results.get('Angle90') or {}
        self._emit('doctype.label', {
            'doc_type': self.results._meta_results.get('DocType'),
            'doc_type_confidence': self.results._meta_results.get('Quality', {}).get('DocConf'),
            'angle': _angle90.get('angle'),
            'angle_confidence': _angle90.get('confidence'),
        })
        self._emit('rotate', img)

        doc_type = self.results.doctype
        if doc_type == 'NONE' and get_doc_borders:
            # Borders-first fallback: a hard but legitimate shot (strong
            # perspective, small document scale, occluded header) can push the
            # raw-frame embedding past the metric NONE-threshold while the
            # same classifier reads the border-cropped document confidently.
            # Costs one extra DocDetector run on NONE frames only. Measured
            # (docs/progress-log.md, 2026-08-02): recovered 6/6 synthetic
            # NONE cases at conf 0.98+, zero new false-accepts on a
            # no-document negative set.
            self._model_call(self._doc_detector, img)
            if self.results._meta_results['DocDetector']['segm']:
                self._model_call(self._doctype_angle,
                                 self.results.img_with_fixed_perspective)
                doc_type = self.results.doctype
                if is_spread_doctype(doc_type):
                    # The fallback crop above ran while the type was still
                    # unknown (max_pages=1), so a two-page passport spread
                    # (internal or external) lost its second page before OCR
                    # could see it. Now that the type is known, redo border
                    # detection on the same pre-crop frame: _doc_detector reads
                    # the recovered type and allows the two-page stitch. Type
                    # and angle stay as classified on the single page (measured
                    # reliable there); only the canvas is rebuilt.
                    angle = self.results.angle
                    self._model_call(self._doc_detector, img)
                    img = self.results.img_with_fixed_perspective
                    self._canvas(self._borders_geometry())
                    self._canvas(QuarterTurns(img.shape[1], img.shape[0], int(angle // 90)))
                    for _ in range(angle // 90):
                        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                else:
                    img = self.results.rotated_image
                    # the crop of the first border detection, then the turn the
                    # re-classification asked for on it
                    self._canvas(self._borders_geometry())
                    self._canvas(self.results._meta_results['Angle90']['geometry'])
        if doc_type == 'NONE':
            print("[!] The document on picture has unknown type")
            return self.results
        # labels are '<TYPE>_<YEAR>'; tolerate a missing year suffix
        parts = doc_type.rsplit('_', maxsplit=1)
        doc_type, year = (parts[0], parts[1]) if len(parts) == 2 else (parts[0], None)
        self.ocr_options = OCROptionsClass.make_options(doc_type)
        self._doc_year = year

        # Quality checks (Glare/Blur/PrintSpoofing/LCDSpoofing) and border
        # detection all take the same rotated image and are mutually
        # independent, so when low_quality=True (default) - meaning the
        # quality verdict never gates whether border detection runs - they
        # run concurrently (see _quality_and_borders_parallel). When
        # low_quality=False, the quality verdict decides whether to run
        # (skip) the heavier border detector at all, so that early-exit
        # optimization requires the original sequential order.
        pre_borders_img = img
        pre_borders_geom = self.results._meta_results.get('Geometry')
        if check_quality and get_doc_borders and low_quality:
            self._quality_and_borders_parallel(img)
            if self._has_page_registrar():
                self._model_call(self._register_pages, img)
            if self.page_geometry is not None:
                self._model_call(self._geometry_pages, img)
            img = self.results.img_with_fixed_perspective
            self._emit('quality', self.results.quality)
            self._emit('borders.segments', _segments_payload(self.results._meta_results))
            self._emit('borders.canvas', img)
            self._model_call(self._deskew, img)
            img = self.results.img_with_fixed_perspective
            self._canvas(self._borders_geometry())
            self._emit('deskew.canvas', img)
        else:
            #getting quality
            if check_quality:
                self._model_call(self._glare, img)
                self._model_call(self._blur, img)
                self._model_call(self._print_spoofing, img)
                self._model_call(self._lcd_spoofing, img)

            # checking quality of doc
            if not low_quality:
                quality = self.results.quality
                # DocConf is a confidence (1.0 = exact centroid hit, <=0 = past the
                # metric threshold), so the gate is a MINIMUM: reject below docconf.
                if quality.get('Glare', False) == 'bad' or quality.get('Blur', False) == 'bad' or quality['DocConf'] < docconf:
                    print("[!] Doc quality is too low. You can check using results.quality, "
                          "or bypass using low_quality=True")
                    return self.results


            self._emit('quality', self.results.quality)

            #detecting doc
            if get_doc_borders:
                self._model_call(self._doc_detector, img)
                if self._has_page_registrar():
                    self._model_call(self._register_pages, img)
                if self.page_geometry is not None:
                    self._model_call(self._geometry_pages, img)
                img = self.results.img_with_fixed_perspective
                self._emit('borders.segments', _segments_payload(self.results._meta_results))
                self._emit('borders.canvas', img)
                # correct residual tilt so text lines are horizontal (helps field
                # detection, line/word splitting and OCR; train==inference)
                self._model_call(self._deskew, img)
                img = self.results.img_with_fixed_perspective
                self._canvas(self._borders_geometry())
                self._emit('deskew.canvas', img)

        # Layer B document suitability gate (calibrated on real docs + degradations)
        quality_gate = normalize_quality_gate_mode(quality_gate)
        qn_glare_map = None
        if quality_gate != 'off':
            qn_out = None
            qn_model = getattr(self, 'quality_net', None)
            if qn_model is not None and img is not None:
                qn_out = qn_model.predict(img, include_maps=True)
                qn_glare_map = qn_out.pop('_glare_map', None) if isinstance(qn_out, dict) else None
                self.results._meta_results['QualityNet'] = qn_out
            gate_result = evaluate_quality_gate(
                doc_img=img,
                frame_shape=getattr(self, '_input_frame_shape', None),
                document_box=self.results.document_box,
                segm=(self.results._meta_results.get('DocDetector') or {}).get('segm'),
                pre_borders_geom=pre_borders_geom,
                doc_conf=self.results._meta_results.get('Quality', {}).get('DocConf'),
                quality_scores=self.results._meta_results.get('QualityScores') or {},
                quality_net=qn_out,
                mode=quality_gate,
            )
            self.results._meta_results['QualityGate'] = gate_result
            if gate_result['stopped']:
                return self.results

        # detecting fields
        if find_text_fields:
            #Intpassport has licence number rotated 90 deg
            rotate_licence = self.ocr_options.needs_licence_rotation
            self._model_call(self._fields_detector, img, rotate_licence=rotate_licence)
            text_fields = self.results.text_fields_meta
            bboxes = text_fields.get('bbox') if text_fields else None
            if quality_gate != 'off':
                apply_field_glare_check(
                    self.results._meta_results.get('QualityGate'),
                    img,
                    bboxes,
                    glare_map=qn_glare_map,
                    doc_type=self.results.doctype,
                )
            self._emit('fields.bbox', bboxes)
        else:
            return self.results

        # registration address (INTPASSPORTADDR): detect address lines, order by Y,
        # split each line into words and OCR (printed text)
        if ocr and getattr(self.ocr_options, 'has_address', False):
            self._model_call(self._address_lines, img)
            if (not self.results._meta_results.get('Address_lines')
                    and get_doc_borders
                    and pre_borders_img is not None
                    and pre_borders_img is not img
                    and (img.shape[0] * img.shape[1]) < 0.75 * (pre_borders_img.shape[0] * pre_borders_img.shape[1])):
                # Borders can drop the stamped page of a bright flat two-page
                # registration spread (keeping the empty opposite page and
                # rejecting the stamp box by area ratio). Retry address lines
                # on the pre-borders upright image before the paper-texture
                # NONE gate; blank paper still yields zero lines.
                saved_geom = self.results._meta_results.get('Geometry')
                self.results._meta_results['Geometry'] = pre_borders_geom
                self._model_call(self._address_lines, pre_borders_img)
                if self.results._meta_results.get('Address_lines'):
                    img = pre_borders_img
                    if isinstance(self.results._meta_results.get('DocDetector'), dict):
                        self.results._meta_results['DocDetector']['warped_img'] = pre_borders_img
                else:
                    self.results._meta_results['Geometry'] = saved_geom
            if not self.results._meta_results.get('Address_lines'):
                # Paper-texture gate: the registration page is mostly bare
                # paper, so the metric classifier accepts document-free paper
                # textures as INTPASSPORTADDR (measured 2026-08-02, see
                # docs/progress-log.md). A real registration page virtually
                # always has detectable address lines (49/50 on the test set);
                # zero lines on an accepted "address page" marks a false
                # accept, so reject it the same way the doctype stage does.
                print("[!] The document on picture has unknown type")
                self.results._meta_results['DocType'] = 'NONE'
                self.results._meta_results['Quality']['DocConf'] = 0.0
                return self.results
            self._model_call(self._registration_stamps, img)
            self._emit('address.lines', self.results._meta_results.get('Address_lines'))
            self._emit('address.stamps', self.results._meta_results.get('RegistrationStamps'))

        #splitting words
        if text_fields:
            self._model_call(self._split_words, text_fields.copy(), doc_type)
            words_splitted = self.results.words_patches
            # The way back to the input image (geometry.py): field, word and address-line
            # quadrilaterals, or None per key when this run's way back is not known.
            self._emit('quads', self.results._meta_results.get('Quads'))

            #OCR words
            if ocr and words_splitted:
                self._model_call(self._ocr, words_splitted, doc_type)
                self._reread_dates_whole()
                self._normalize_dates()
                self._read_leasing(doc_type)

        # Verdict per field (docs/plan-field-validation.md): the last step, over the
        # finished reading, which it never changes. After BOTH reading paths - the
        # registration page reads its address lines without text fields, and its
        # fields must get their (unchecked) entries too.
        has_ocr = bool(ocr and self.results._meta_results.get('OCR'))
        if has_ocr:
            self.results._meta_results['FieldChecks'] = field_checks(
                self.results._meta_results['OCR'], self.results.doctype or doc_type)
            self._emit('checks', self.results._meta_results['FieldChecks'])

        resolved_type = self.results.doctype or doc_type
        # Always decode 2D barcodes on types that carry one (DLBACK PDF417,
        # BIRTHCERT_2018 QR) even when authenticity='off', so results.barcode
        # and pair_sides (DL <-> DLBACK) keep working independently.
        barcode = self._decode_barcode(img, resolved_type)
        if barcode is not None:
            self.results._meta_results['Barcode'] = barcode

        authenticity_mode = normalize_authenticity_mode(authenticity)
        if authenticity_mode != 'off':
            spread_numbers = (
                self._read_spread_licence_numbers(img, resolved_type)
                if has_ocr else None
            )
            self.results._meta_results['Authenticity'] = evaluate_authenticity(
                self.results._meta_results.get('OCR') or {},
                resolved_type,
                field_checks=self.results._meta_results.get('FieldChecks'),
                spread_numbers=spread_numbers,
                barcode=barcode,
                canvas=img,
                text_fields_meta=self.results.text_fields_meta,
                quality=self.results._meta_results.get('Quality'),
                quality_scores=self.results._meta_results.get('QualityScores'),
            )

        return self.results

    def _decode_barcode(self, canvas, doc_type: Optional[str]) -> Optional[dict]:
        """Decode 2D barcode on document types that carry one (DLBACK PDF417, BIRTHCERT_2018 QR)."""
        if canvas is None or not doc_type:
            return None
        upper = doc_type.upper()
        decoder = None
        if upper.startswith('DLBACK'):
            decoder = decode_dl_pdf417
        elif upper == 'BIRTHCERT_2018':
            decoder = decode_birthcert_qr
        if decoder is None:
            return None
        decoded = decoder(canvas)
        if decoded is not None:
            return decoded
        # Fallback to pre-borders rotated image: Borders perspective warp can
        # occasionally clip or soften edge PDF417 bars or corner QR modules.
        rotated = self.results.rotated_image
        if rotated is not None and rotated is not canvas:
            decoded = decoder(rotated)
            if decoded is not None:
                decoded['position'] = None  # coordinates were in pre-borders space, not canvas
                decoded['strategy'] = f"rotated_fallback:{decoded.get('strategy', '')}"
                return decoded
        return None

    @staticmethod
    def _cross_check_paired_sides(documents: List[PipelineResults]) -> None:
        """Attach front-vs-back PDF417 cross-validation to paired DL documents.

        Mirrors ``dl_back_pdf417_match`` onto both front (``DL_*``) and back
        (``DLBACK_*``). Also handles the single-card two-sided scan case where
        exactly one unpaired ``DL`` and one unpaired ``DLBACK`` (with decoded
        barcode) lie in the same frame with differing licence numbers — so
        forging the front licence number cannot evade cross-validation.
        """
        checked_pairs: list[tuple[PipelineResults, PipelineResults]] = []
        for doc in documents:
            if doc.paired_with is None or doc.paired_with >= len(documents):
                continue
            if _doc_family(doc.doctype) != 'DL':
                continue
            partner = documents[doc.paired_with]
            if not (partner.doctype or '').upper().startswith('DLBACK'):
                continue
            checked_pairs.append((doc, partner))

        unpaired_fronts = [
            d for d in documents
            if d.paired_with is None and _doc_family(d.doctype) == 'DL'
        ]
        unpaired_backs = [
            d for d in documents
            if d.paired_with is None
            and (d.doctype or '').upper().startswith('DLBACK')
            and d.barcode is not None
        ]
        if len(unpaired_fronts) == 1 and len(unpaired_backs) == 1:
            checked_pairs.append((unpaired_fronts[0], unpaired_backs[0]))

        for front, back in checked_pairs:
            check = cross_check_dl_sides(front, back)
            front._meta_results['Authenticity'] = merge_authenticity_check(
                front._meta_results.get('Authenticity'),
                'dl_back_pdf417_match',
                check,
                doc_type=front.doctype,
            )
            back._meta_results['Authenticity'] = merge_authenticity_check(
                back._meta_results.get('Authenticity'),
                'dl_back_pdf417_match',
                check,
                doc_type=back.doctype,
            )

    def _read_spread_licence_numbers(self, canvas, doc_type: Optional[str]) -> Optional[dict]:
        """Read the secondary page's vertical series/number on an internal passport spread.

        ``_split_words`` keeps only the highest-confidence ``Licence_number`` box for
        ``OCR``, saving all candidates in ``_spread_licence_candidates``. Here we reuse
        ``OCR['Licence_number']`` for whichever half of the spread held the primary box
        and OCR only the opposite half's best box (page 2 = upper half, page 3 = lower
        half) without mutating ``WordsDetector``, ``OCR``, ``Quads`` or probe stages.
        """
        if _doc_family(doc_type) != 'INTPASSPORT' or canvas is None:
            return None
        candidates = getattr(self, '_spread_licence_candidates', None) or []
        if len(candidates) < 2:
            return None
        mid_y = canvas.shape[0] / 2.0
        p2_cands = [c for c in candidates if c['y_center'] < mid_y]
        p3_cands = [c for c in candidates if c['y_center'] >= mid_y]
        if not p2_cands or not p3_cands:
            return None

        best_p2 = max(p2_cands, key=lambda c: c['conf'])
        best_p3 = max(p3_cands, key=lambda c: c['conf'])
        primary_text = (self.results._meta_results.get('OCR') or {}).get('Licence_number')

        def read_cand(cand: dict) -> Optional[str]:
            if cand['is_primary'] and primary_text:
                return primary_text
            patch = cand['patch']
            if patch is None or getattr(patch, 'size', 0) == 0:
                return None
            det = self.words_detector.predict_transform(patch)[self.words_detector.model_name]
            words = [w for w in (det.get('warped_img') or []) if w is not None and w.size > 0]
            if not words:
                words = [patch]
            parts = []
            for w in words:
                raw = self.ocr_cyr.predict(w)[self.ocr_cyr.model_name]['ocr_output']
                cleaned = self.ocr_cyr.fix_errors(field_type='Licence_number', text=raw)
                if cleaned:
                    parts.append(cleaned)
            text = ' '.join(parts).replace('  ', ' ').strip()
            return text or None

        out = {'page2': read_cand(best_p2), 'page3': read_cand(best_p3)}
        self.results._meta_results['SpreadLicenceNumbers'] = out
        return out

    def _model_call(self, func, *args, **kwargs):
        """ Wrapper for making timing calculations."""
        time_start = perf_counter()
        result = func(*args, **kwargs)
        self.results.timings = {func.__name__: round(perf_counter() - time_start, 4)}
        return result

    def _load_image(self, img_path: Union[Path, str, np.ndarray]) -> np.ndarray:
        """Decode the input (a path, or an RGB array passed as is) at its full size.

        Applies a minimal protective guard against empty/degenerate arrays and
        huge rasters / decompression bombs (checked from the file header before
        ``cv2.imdecode`` when loading from disk). Stricter API-level guards
        (blank/solid frames, micro-resolution ``< 150`` px, extreme aspect
        ratios ``> 10:1``) live in ``service/core/image_guard.py`` so that
        ``Pipeline.warmup()`` (uniform grey ``900x1400`` array) and low-level
        synthetic library tests remain unaffected.
        """
        if isinstance(img_path, (Path, str)):
            p = Path(img_path)
            raw = p.read_bytes()
            if not raw:
                raise ValueError(f"Could not decode image (empty file): {p}")
            validate_encoded_header(raw, source=str(p))
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not decode image: {p}")
            validate_image_array(img, source=str(p))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.results._meta_results['image_path'] = p.as_posix()
            return img
        if isinstance(img_path, np.ndarray):
            validate_image_array(img_path)
            return img_path
        raise TypeError(f"Unsupported image type: {type(img_path).__name__}")

    def _prepare_image(self, img_path: Union[Path, str, np.ndarray], img_size: int = 1500,
                       crop: Optional[tuple] = None):
        """
        Load image, cut the document out of it (crop), and resize.

        Args:
            img_path: Path to input image, or the image already loaded.
            img_size: Resize image to this size.
            crop: (x0, y0, x1, y1) on the input image - the document to read; None
                reads the whole image.

        Returns:
            np.ndarray: Loaded and resized image.
        """
        if img_size <= 0:
            raise ValueError(f"img_size must be positive, got {img_size}")
        img = self._load_image(img_path)
        maps = ()
        if crop is not None:
            x0, y0, x1, y1 = crop
            img = img[y0:y1, x0:x1]
            maps = (Offset(-x0, -y0),)

        # check size of image, and resize if above 1500
        h, w = img.shape[:2]
        if h <= 0 or w <= 0:
            raise ValueError(f"Empty image after crop: shape={img.shape}")
        ratio = max(max(h, w) / img_size, 1)
        new_h, new_w = max(1, int(h // ratio)), max(1, int(w // ratio))
        img = cv2.resize(img, dsize=(new_w, new_h), interpolation=cv2.INTER_LINEAR)

        self.results._meta_results['original_img'] = img
        # The first maps of the canvas every later stage reads (geometry.py): the
        # crop of the document, then the resize
        self.results._meta_results['Geometry'] = Chain(maps + (Scale(new_w / w, new_h / h),))

        return img
