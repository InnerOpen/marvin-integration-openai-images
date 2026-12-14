"""The SDK's conformance kit for integration providers."""

import pytest
from marvin_integration_sdk.testing import IntegrationContract

from marvin_integration_openai_images import OpenAIImagesProvider


class TestContract(IntegrationContract):
    @pytest.fixture
    def provider(self):
        return OpenAIImagesProvider()

    def test_declares_its_logo(self, provider):
        assert provider.logo == "logo.svg"
