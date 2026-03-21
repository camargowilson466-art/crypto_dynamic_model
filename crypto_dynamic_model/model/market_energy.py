def market_energy(open_interest, liquidity):

    if liquidity <= 0:
        return 0

    return open_interest / liquidity