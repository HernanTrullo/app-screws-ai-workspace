import lang.spanish as es
class NumberValuesDiferentNumberListDf(Exception):
    """Exception raised for empty lists

    Attributes:
        message
    """

    def __init__(self, message=es.error_messaje_raise_diferent_values):
        self.message = message
        super().__init__(self.message)