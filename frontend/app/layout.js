import "./globals.css";

export const metadata = { title: "Predictive Fleet Dispatch Simulator" };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
