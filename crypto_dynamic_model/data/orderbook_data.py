def get_orderbook(exchange, symbol, limit=50):

    orderbook = exchange.fetch_order_book(symbol, limit=limit)

    return orderbook