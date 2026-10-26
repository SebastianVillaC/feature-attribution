"""
Faithfulness por perturbación de entrada (input perturbation / token flipping).

Réplica de Achtibat et al. (ICML 2024), Apéndice B.2 (p. 23), Eq. 31-32, con la métrica
de Blücher et al. (TMLR 2024): área entre las curvas LeRF y MoRF (Tabla 1, p. 8).

  R_i     relevancia del token i, ya agregada sobre la dimensión del embedding   (Eq. 31)
  b = 0   baseline: se reemplaza el vector de embedding COMPLETO del token por ceros (p. 23)
  x^k     entrada con los k primeros tokens del orden ya volteados, k = 0..N-1
  f(x)    logit de la clase j predicha sobre la entrada original, sin softmax  (p. 8)
  A       = 1/N · Σ_{k=0}^{N-1} f(x^k)                                       (Eq. 32)
  ΔA^F    = A^F_LeRF − A^F_MoRF        más alto = más fiel; atribución aleatoria ≈ 0

Archivo compartido por todos los métodos (AttnLRP, IG, ...): la métrica debe ser idéntica.
No sabe nada del modelo, del dataset ni del método: recibe f, los embeddings, las relevancias
y qué posiciones se pueden perturbar.

Notación de los comentarios:
  T = tokens del prompt completo · N = tokens perturbables (len(positions))
  d = dimensión del embedding (2048 en Llama-3.2-1B) · B = tamaño del lote
"""
import torch


# Solo forwards: no se necesita gradiente (ahorra memoria y tiempo).
@torch.no_grad()
def flip_curve(f, embeds, order, batch_size=16):
    """Curva f(x^0), ..., f(x^{N-1}).  embeds: (1, T, d) · order: posiciones en orden de volteo.

    Ejemplo con N = 6 y batch_size = 4:
      lote 1 -> k = 0, 1, 2, 3   (0, 1, 2 y 3 tokens en cero)
      lote 2 -> k = 4, 5
      resultado: tensor (6,) con f(x^0), ..., f(x^5)
    """
    curve = []                                         # aquí se van guardando los valores f(x^k) de cada lote
    # k0 = primer paso k de cada lote: 0, batch_size, 2·batch_size, ... (hasta N-1)
    for k0 in range(0, len(order), batch_size):
        # Los pasos k que entran en este lote (el último lote puede ser más corto)
        ks = range(k0, min(k0 + batch_size, len(order)))
        # Una copia de la entrada ORIGINAL por cada paso del lote: (1, T, d) -> (len(ks), T, d).
        # Cada x^k se arma desde la original (no desde x^{k-1}): da lo mismo que ir acumulando
        # y permite calcular varios pasos en un solo forward.
        x = embeds.repeat(len(ks), 1, 1)
        # b = fila del lote, k = cuántos tokens se ponen a cero en esa fila
        for b, k in enumerate(ks):
            # g^F (Ap. B.2): en la copia b, los primeros k tokens del orden pasan al baseline 0.
            # order[:k] son posiciones del prompt; se anula su vector de embedding completo (las d dims).
            # Con k = 0, order[:0] está vacío: la fila queda igual a la entrada original, x^0.
            x[b, order[:k]] = 0.0
        # Un forward para todo el lote: f devuelve (len(ks),), el logit de la clase j en cada copia
        curve.append(f(x))
    # Une los lotes en una sola curva (N,): [f(x^0), f(x^1), ..., f(x^{N-1})]
    return torch.cat(curve)


def delta_A(f, embeds, relevance, positions, batch_size=16):
    """f: (B, T, d) -> (B,) · relevance: (T,) · positions: índices (long) de los tokens perturbables."""
    # relevance[positions]: relevancias solo de los tokens perturbables, (N,).
    # argsort(descending=True): sus índices ordenados de MAYOR a MENOR relevancia, con signo
    #   (los de relevancia negativa, que empujan contra la clase j, quedan al final).
    # positions[...]: traduce esos índices (0..N-1) a posiciones reales dentro del prompt (0..T-1).
    morf = positions[relevance[positions].argsort(descending=True)]   # Most Relevant First
    # LeRF = el mismo orden invertido (Blücher et al. 2024): primero los menos relevantes / más negativos.
    # Al ser exactamente el inverso, una atribución aleatoria da curvas iguales en promedio -> ΔA ≈ 0.
    lerf = morf.flip(0)                                                # Least Relevant First
    c_morf = flip_curve(f, embeds, morf, batch_size)   # (N,) curva quitando primero lo más relevante
    c_lerf = flip_curve(f, embeds, lerf, batch_size)   # (N,) curva quitando primero lo menos relevante
    # Área de cada curva = su promedio (Eq. 32): A = 1/N · Σ_k f(x^k).
    # .item() convierte el tensor de un elemento a número de Python.
    return {"A_MoRF": c_morf.mean().item(),            # bajo = fiel: el logit cae rápido al quitar lo relevante
            "A_LeRF": c_lerf.mean().item(),            # alto = fiel: el logit se mantiene al quitar lo irrelevante
            "dA": (c_lerf.mean() - c_morf.mean()).item(),   # ΔA^F = A_LeRF − A_MoRF (Tabla 1)
            # Las curvas completas, en CPU, para graficarlas o revisarlas después
            "curves": (c_morf.cpu(), c_lerf.cpu())}