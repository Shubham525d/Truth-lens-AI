class ReportEngine:

    def build_report(self, analysis):

        prediction = analysis["prediction"]

        ela = analysis.get("ela", {})

        noise = analysis.get("noise", {})

        metadata = analysis.get("metadata", {})

        xai = analysis.get("xai", {})

        confidence = prediction["confidence"]

        indicators = self.generate_indicators(
            ela,
            noise,
            metadata
        )

        return {

            "prediction":
                prediction["prediction"],

            "confidence":
                confidence,

            "risk_level":
                self.get_risk_level(confidence),

            "indicators":
                indicators,

            "heatmap":
                xai,

            "recommendation":
                self.generate_recommendation(
                    confidence
                )
        }

    def get_risk_level(self, confidence):

        if confidence > 90:
            return "HIGH"

        elif confidence > 70:
            return "MEDIUM"

        return "LOW"

    def generate_recommendation(
        self,
        confidence
    ):

        if confidence > 90:
            return (
                "Avoid sharing until authenticity "
                "is verified."
            )

        return (
            "No major manipulation indicators "
            "detected."
        )

    def generate_indicators(
        self,
        ela,
        noise,
        metadata
    ):

        indicators = []

        if ela.get("ela_score", 0) > 0.7:

            indicators.append(
                "Compression inconsistencies detected"
            )

        if noise.get("mismatch_score", 0) > 0.7:

            indicators.append(
                "Noise fingerprint inconsistencies detected"
            )

        if noise.get("synthetic_score", 0) > 0.8:

            indicators.append(
                "Synthetic texture characteristics detected"
            )

        if metadata.get("metadata_missing"):

            indicators.append(
                "Metadata anomalies detected"
            )

        return indicators