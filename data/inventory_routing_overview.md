# Inventory Routing and Replenishment: A Short Overview

## The inventory routing problem (IRP)

The inventory routing problem addresses how a supplier should coordinate two
decisions that are usually handled separately: when and how much to deliver to
each customer (inventory management), and how to sequence the delivery vehicles
that make those trips (vehicle routing). Solving them together can lower total
cost, because a slightly earlier or larger delivery to one customer may let a
single truck serve several customers on one route.

Typical IRP settings are vendor-managed inventory, where the supplier monitors
customer stock levels and decides replenishment, and fuel or bulk-goods
distribution, where customers consume product steadily and must not run out.
The objective is usually to minimise transport cost plus inventory holding
cost, subject to vehicle capacity, tank capacity and no-stockout constraints.

## Economic Order Quantity (EOQ)

EOQ is the order size that minimises the sum of ordering cost and holding cost
for a single item with steady demand. It is the square root of
(2 x annual demand x cost per order / holding cost per unit per year). Larger
orders mean fewer orders but more stock on hand; EOQ balances the two.

## Safety stock

Safety stock is extra inventory kept to protect against variability in demand
or lead time. A common estimate multiplies a z-score for the target service
level by the standard deviation of demand and the square root of the lead time.
Higher service levels need a larger z-score and therefore more safety stock.

## Reorder point

The reorder point is the stock level at which a new order is triggered. It is
the expected demand during the lead time plus the safety stock. When on-hand
stock falls to or below the reorder point, replenishment should be placed.
