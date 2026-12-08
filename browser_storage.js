const storageKey = "spendwise.transactions.v1";

export default function ({ data, setStateValue }) {
    let report;
    try {
        const stored = localStorage.getItem(storageKey);
        if (data.save) {
            if (stored !== data.previous && stored !== data.snapshot) {
                report = { error: "conflict" };
            } else {
                if (stored !== data.snapshot) {
                    localStorage.setItem(storageKey, data.snapshot);
                }
                report = { snapshot: data.snapshot };
            }
        } else if (data.load) {
            report = { snapshot: stored };
        }
    } catch {
        report = { error: "unavailable" };
    }
    if (report && JSON.stringify(report) !== JSON.stringify(data.report)) {
        setStateValue("report", report);
    }
}
