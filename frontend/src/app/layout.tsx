import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LoanPulse AI | Loan Approval Prediction (KNN)",
  description: "Real-time loan eligibility and approval prediction powered by K-Nearest Neighbors ML Model.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="antialiased selection:bg-blue-100 selection:text-blue-900">
        {children}
      </body>
    </html>
  );
}
