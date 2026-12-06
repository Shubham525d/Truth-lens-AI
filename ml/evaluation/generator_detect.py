def detect_generator(fake_score, freq_score):
    if fake_score > 0.85 and freq_score > 0.80:
        return "GAN-generated"

    elif fake_score > 0.75 and freq_score > 0.60:
        return "Stable Diffusion-like"

    elif fake_score > 0.65:
        return "FaceSwap-like"

    elif fake_score > 0.50:
        return "Possible Synthetic"

    else:
        return "Unknown / Real"