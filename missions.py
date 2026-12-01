from sssf import pump_power

MISSIONS = {
    "Survive the hold": "Keep the box under T_lim through a 5 min gap and 600 s ascent.",
    "Minimum pump power": "Meet 'Survive the hold' with the lowest pump power.",
    "No condensation": "Meet the limit without T_in below the pad dew point.",
}

def score(res, p, dew_point, k_loop=2e14, eta=0.5):
    W, dP = pump_power(p["mdot"], 998.0, k_loop, eta)
    checks = {
        "under_limit": bool(res["T_peak"] <= p["T_lim"]),
        "no_condensation": bool(p["T_in"] >= dew_point),
        "energy_closed": bool(res["err_pct"] < 0.1),
    }
    margin_K = p["T_lim"] - res["T_peak"]
    return {"checks": checks, "margin_K": margin_K,
            "pump_W": W, "dP_kPa": dP / 1e3}