// Sample JSON data (replace this with your actual fetch logic)
const jsonData = [
  {
    "Financial Year": 2018,
    Month: "January",
    "Total Revenue (?)": "75,00,00,000",
    "COGS (?)": "56,25,00,000",
    "Gross Profit (?)": "18,75,00,000",
    "Operating Expenses (?)": "15,00,00,000",
    "Net Profit (?)": "3,75,00,000",
  },
  {
    "Financial Year": 2018,
    Month: "February",
    "Total Revenue (?)": "73,50,00,000",
    "COGS (?)": "55,12,50,000",
    "Gross Profit (?)": "18,37,50,000",
    "Operating Expenses (?)": "14,70,00,000",
    "Net Profit (?)": "3,67,50,000",
  },
  // Add more data as needed...
];

// Function to parse revenue data
function parseData(data) {
  return data.map((entry) => ({
    month: entry.Month,
    revenue: parseFloat(
      entry["Total Revenue (?)"].replace(/,/g, "").replace("₹", "")
    ),
  }));
}

// Create Chart.js chart
function createRevenueChart(data) {
  const parsedData = parseData(data);

  const ctx = document.getElementById("revenueChart").getContext("2d");
  const chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: parsedData.map((d) => d.month),
      datasets: [
        {
          label: "Total Revenue",
          data: parsedData.map((d) => d.revenue),
          borderColor: "rgba(75, 192, 192)",
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      scales: {
        y: {
          beginAtZero: true,
        },
      },
    },
  });
}

// Create D3.js chart (e.g., bar chart)
function createD3Chart(data) {
  const parsedData = parseData(data);

  const svgWidth = 600;
  const svgHeight = 400;

  const svg = d3
    .select("#d3Chart")
    .append("svg")
    .attr("width", svgWidth)
    .attr("height", svgHeight);

  const xScale = d3
    .scaleBand()
    .domain(parsedData.map((d) => d.month))
    .range([0, svgWidth])
    .padding(0.1);

  const yScale = d3
    .scaleLinear()
    .domain([0, d3.max(parsedData, (d) => d.revenue)])
    .range([svgHeight, 0]);

  svg
    .selectAll(".bar")
    .data(parsedData)
    .enter()
    .append("rect")
    .attr("class", "bar")
    .attr("x", (d) => xScale(d.month))
    .attr("y", (d) => yScale(d.revenue))
    .attr("width", xScale.bandwidth())
    .attr("height", (d) => svgHeight - yScale(d.revenue))
    .attr("fill", "steelblue");
}

// Initialize charts
createRevenueChart(jsonData);
createD3Chart(jsonData);
