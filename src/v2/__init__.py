"""Instance v2: rebuilt Vietnam -> North-East Asia reefer case study.

Every parameter
carries a source tag that cites a line of ``sourcing_notes/*.md`` or
is flagged ``ASSUMED``.

Modules:
    sources     source-tag constants (one place to cite the data sheets)
    network     ports, legs, candidate routes, distance cross-check
    products    product kinetics, buyer acceptance, economics
    calibration delay-model parameters and the calibration table
    generator   scenario generator with disjoint seed streams per role
    routes      linear route model (coordinates -> stage hours)
    policy      trigger catalog and vectorized policy evaluation
    separation  regional worst-case MILPs (cost and quality)
    ccg         robust-satisficing column-and-constraint generation
    gates       pooled and five-fold statistical gates
    pipeline    catalog -> screen -> certify -> confirm, plus comparator
"""
