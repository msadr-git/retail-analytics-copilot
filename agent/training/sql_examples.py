"""Handcrafted NL2SQL training data for DSPy BootstrapFewShot."""

from __future__ import annotations

import dspy
from textwrap import dedent

SCHEMA_SNIPPET = dedent(
    """
    Orders(OrderID, CustomerID, EmployeeID, OrderDate)
    "Order Details"(OrderID, ProductID, UnitPrice, Quantity, Discount)
    Products(ProductID, ProductName, SupplierID, CategoryID, UnitPrice)
    Categories(CategoryID, CategoryName)
    Customers(CustomerID, CompanyName)
    """
).strip()

CONTEXT_MARKETING = dedent(
    """
    # Northwind Marketing Calendar (1997)
    ## Summer Beverages 1997
    - Dates: 1997-06-01 to 1997-06-30
    ## Winter Classics 1997
    - Dates: 1997-12-01 to 1997-12-31
    """
).strip()

NL2SQL_TRAINSET = [
    dspy.Example(
        question="During 'Summer Beverages 1997', which product category had the highest total quantity sold?",
        schema_info=SCHEMA_SNIPPET,
        context=CONTEXT_MARKETING,
        sql=dedent(
            """
            SELECT c.CategoryName AS category,
                   SUM(od.Quantity) AS total_quantity
            FROM Orders o
            JOIN "Order Details" od ON o.OrderID = od.OrderID
            JOIN Products p ON od.ProductID = p.ProductID
            JOIN Categories c ON p.CategoryID = c.CategoryID
            WHERE o.OrderDate >= '1997-06-01'
              AND o.OrderDate < '1997-07-01'
            GROUP BY c.CategoryName
            ORDER BY total_quantity DESC
            LIMIT 1;
            """
        ).strip(),
    ).with_inputs("question", "schema_info", "context"),
    dspy.Example(
        question="Using the KPI definition for AOV, what was the Average Order Value during 'Winter Classics 1997'?",
        schema_info=SCHEMA_SNIPPET,
        context=CONTEXT_MARKETING,
        sql=dedent(
            """
            SELECT ROUND(
                SUM(od.UnitPrice * od.Quantity * (1 - od.Discount))
                / COUNT(DISTINCT o.OrderID),
                2
            ) AS AverageOrderValue
            FROM Orders o
            JOIN "Order Details" od ON o.OrderID = od.OrderID
            WHERE o.OrderDate >= '1997-12-01'
              AND o.OrderDate < '1998-01-01';
            """
        ).strip(),
    ).with_inputs("question", "schema_info", "context"),
    dspy.Example(
        question="Top 3 products by total revenue all-time.",
        schema_info=SCHEMA_SNIPPET,
        context="",
        sql=dedent(
            """
            SELECT p.ProductName AS product,
                   SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue
            FROM "Order Details" od
            JOIN Products p ON od.ProductID = p.ProductID
            GROUP BY p.ProductID, p.ProductName
            ORDER BY revenue DESC
            LIMIT 3;
            """
        ).strip(),
    ).with_inputs("question", "schema_info", "context"),
    dspy.Example(
        question="Total revenue from 'Beverages' during the Summer Beverages 1997 campaign.",
        schema_info=SCHEMA_SNIPPET,
        context=CONTEXT_MARKETING,
        sql=dedent(
            """
            SELECT ROUND(
                SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)),
                2
            ) AS total_revenue
            FROM Orders o
            JOIN "Order Details" od ON o.OrderID = od.OrderID
            JOIN Products p ON od.ProductID = p.ProductID
            JOIN Categories c ON p.CategoryID = c.CategoryID
            WHERE c.CategoryName = 'Beverages'
              AND o.OrderDate >= '1997-06-01'
              AND o.OrderDate < '1997-07-01';
            """
        ).strip(),
    ).with_inputs("question", "schema_info", "context"),
    dspy.Example(
        question="Per the gross margin KPI, which customer led in 1997 assuming cost is 70% of UnitPrice?",
        schema_info=SCHEMA_SNIPPET,
        context="",
        sql=dedent(
            """
            SELECT c.CompanyName AS customer,
                   SUM((od.UnitPrice - od.UnitPrice * 0.7) * od.Quantity * (1 - od.Discount)) AS margin
            FROM Orders o
            JOIN "Order Details" od ON o.OrderID = od.OrderID
            JOIN Customers c ON o.CustomerID = c.CustomerID
            WHERE o.OrderDate >= '1997-01-01'
              AND o.OrderDate < '1998-01-01'
            GROUP BY c.CustomerID, c.CompanyName
            ORDER BY margin DESC
            LIMIT 1;
            """
        ).strip(),
    ).with_inputs("question", "schema_info", "context"),
    dspy.Example(
        question="Which department moved the most units during the Summer Beverages 1997 campaign?",
        schema_info=SCHEMA_SNIPPET,
        context=CONTEXT_MARKETING,
        sql=dedent(
            """
            SELECT c.CategoryName AS category,
                   SUM(od.Quantity) AS total_quantity
            FROM Orders o
            JOIN "Order Details" od ON o.OrderID = od.OrderID
            JOIN Products p ON od.ProductID = p.ProductID
            JOIN Categories c ON p.CategoryID = c.CategoryID
            WHERE o.OrderDate >= '1997-06-01'
              AND o.OrderDate < '1997-07-01'
            GROUP BY c.CategoryName
            ORDER BY total_quantity DESC
            LIMIT 1;
            """
        ).strip(),
    ).with_inputs("question", "schema_info", "context"),
]
