# CASCADE reproduction

- Treat PVT-CASCADE and TransCASCADE as required variants for CASCADE changes. Verify the affected entry points for both models.
- Use the shared training and testing entry points and the existing `MODEL_VARIANT` / `--model_variant` selector for both variants.
- Preserve the original CASCADE encoders, decoder, prediction heads and forward paths. Keep dataset adaptation in the training, testing and data pipeline.
