from .evaluator_riemannian import EvaluatorRiemannian


class EvaluatorEuclidean(EvaluatorRiemannian):
    """Evaluator of the Euclidean model, which works on standardised backbone tokens.

    * ``to_latent`` is the identity: tokens stay in the backbone's space, in which the
      decoders read them, and the initial noise is x_0 ~ N(0, I).
    * ``_generate`` standardises the context tokens on the way in; the model returns backbone
      tokens, so nothing is rescaled.
    """

    def to_latent(self, tokens):
        return tokens

    def _generate(self, x_0, context_tokens, target_pose, K, steps, time_shift_s):
        return self.model.generate(x_0.float(), self.model.standardise(context_tokens.float()), target_pose, K,
                                   steps=steps, time_shift_s=time_shift_s)
