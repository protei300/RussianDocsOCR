from .doc_detector import DocDetector
from .document_detector import DocumentDetector
from .blur_detector import Blur
from .glare_detector import Glare
from .textfields_detector import TextFieldsDetector
from .address_lines_detector import AddressLinesDetector
from .address_textkind_classifier import AddressTextKindClassifier
from .registration_stamps import RegistrationStamps
from .lcd_spoofing_detector import LCDSpoofing
from .print_spoofing_detector import PrintSpoofing
from .words_detector import WordsDetector
from .ocr_cyrillic import OCRCyrillic
from .ocr_latin import OCRLatin
from .doctype_angles_classificator import DocTypeAngles
from .deskewer import DocDeskewer
from .page_registration import PageRegistrar
from .quality_net import QualityNet

__all__ = 'DocDetector', 'DocumentDetector', 'TextFieldsDetector', 'Blur', 'Glare', 'LCDSpoofing', 'PrintSpoofing', \
    'WordsDetector', 'OCRCyrillic', 'OCRLatin', \
    'DocTypeAngles', 'DocDeskewer', 'AddressLinesDetector', 'AddressTextKindClassifier', \
    'RegistrationStamps', 'PageRegistrar', 'QualityNet'
