# ENTSO-E day-ahead prices (document type A44)

Request: GET https://web-api.tp.entsoe.eu/api with query parameters
securityToken, documentType=A44, in_Domain, out_Domain, periodStart, periodEnd.
Times are UTC formatted yyyyMMddHHmm. Finland area code (EIC): 10YFI-1--------U (verify against ENTSO-E docs).
The token comes from the ENTSOE_TOKEN environment variable and is a secret.

## Response shape (namespaces vary; ignore them)
```xml
<Publication_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">
  <TimeSeries>
    <Period>
      <timeInterval><start>2026-12-21T23:00Z</start><end>2026-12-22T03:00Z</end></timeInterval>
      <resolution>PT60M</resolution>
      <Point><position>1</position><price.amount>45.10</price.amount></Point>
      <Point><position>2</position><price.amount>41.00</price.amount></Point>
      <Point><position>4</position><price.amount>52.30</price.amount></Point>
    </Period>
  </TimeSeries>
</Publication_MarketDocument>
```
- `position` is 1-based. Start of a point = period start + (position - 1) * resolution.
- Resolution is `PT60M` or `PT15M`.
- A missing position (here 3) means the price repeats the previous one.
- Prices are EUR/MWh. The controller works in c/kWh (divide by 10).
- Tag names contain dots (`price.amount`); compare the local name after the namespace.
- Parse "Z" times with `datetime.fromisoformat(text.replace("Z", "+00:00"))`.
