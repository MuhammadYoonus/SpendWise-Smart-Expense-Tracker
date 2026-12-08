import unittest
from datetime import date
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import database as db
from anomaly_detection import detect_unusual_expenses
from finance import build_monthly_report
from forecasting import forecast_finances
from ml_model import predict_category

APP = Path(__file__).with_name('app.py')


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict('os.environ', {'SPENDWISE_LOCAL_STORAGE': '1'}))
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_patch = patch.object(db, 'DB_PATH', Path(self.tmp.name) / 'expenses.db')
        self.db_patch.start()
        self.addCleanup(self.db_patch.stop)
        db.init_db()

    def app(self):
        at = AppTest.from_file(str(APP), default_timeout=30).run()
        self.assertHealthy(at)
        return at

    def assertHealthy(self, at):
        self.assertEqual([e.message for e in at.exception], [])

    def widget(self, at, kind, label, index=0):
        return [w for w in getattr(at, kind) if w.label == label][index]

    def click(self, at, label):
        self.widget(at, 'button', label).click().run()
        self.assertHealthy(at)

    def test_database_crud_and_persistence(self):
        db.add_expense(date(2026, 10, 1), 'Lunch', 'Food', 100)
        item = db.get_expenses()[0]
        db.update_expense(item['id'], '2026-10-02', 'Bus', 'Transport', 200)
        self.assertEqual(db.get_expenses()[0]['description'], 'Bus')
        db.add_income('2026-10-01', 'Work', 'Salary', 1000)
        income = db.get_incomes()[0]
        db.update_income(income['id'], '2026-10-02', 'Project', 'Freelance', 2000)
        self.assertEqual(db.get_incomes()[0]['amount'], 2000)
        db.set_budget('2026-10', 500)
        db.set_budget('2026-10', 600)
        self.assertEqual(db.get_budget('2026-10'), 600)
        db.save_monthly_plan('2026-10', 5000, 1000)
        db.save_monthly_plan('2026-10', 6000, 2000)
        self.assertEqual(len(db.get_monthly_plans()), 1)
        self.assertEqual(db.get_monthly_plans()[0]['expected_income'], 6000)
        db.init_db()
        self.assertEqual(len(db.get_expenses()), 1)
        db.delete_expense(item['id'])
        db.delete_income(income['id'])
        self.assertEqual(db.get_expenses(), [])
        self.assertEqual(db.get_incomes(), [])

    def test_report_missing_and_zero_plans(self):
        incomes = [{'date': '2026-09-01', 'amount': 1000}]
        expenses = [{'date': '2026-10-01', 'amount': 100}]
        report = build_monthly_report(incomes, expenses, [])
        self.assertEqual(report['Actual Net'].tolist(), [1000, -100])
        self.assertTrue(report['Expected Net'].isna().all())
        report = build_monthly_report([], [], [{'month': '2026-11', 'expected_income': 0, 'expected_expenses': 0}])
        self.assertEqual(report.iloc[0]['Expected Net'], 0)
        self.assertEqual(len(build_monthly_report([], [], []).columns), 9)

    def test_empty_app(self):
        at = self.app()
        self.assertIn('🔮 Smart Forecasting', [tab.label for tab in at.tabs])
        self.assertEqual(len(at.tabs[0].metric), 6)
        self.assertEqual(len(at.main.metric), 10)

    def test_demo_restores_same_browser_and_isolates_other_browsers(self):
        db.add_expense(date.today(), 'Old shared expense', 'Other', 100)
        db.add_income(date.today(), 'Old shared income', 'Salary', 1000)
        saved_snapshot = None

        def browser_component(*, data, **kwargs):
            nonlocal saved_snapshot
            if data['save']:
                self.assertEqual(data['previous'], saved_snapshot)
                saved_snapshot = data['snapshot']
            return SimpleNamespace(report={'snapshot': saved_snapshot})

        with (
            patch.dict('os.environ', {'SPENDWISE_LOCAL_STORAGE': '0'}),
            patch('browser_storage._storage', browser_component),
        ):
            first = self.app()
            first.text_input(key='new_expense_description').set_value('Session one expense')
            first.number_input(key='new_expense_amount').set_value(100)
            self.click(first, '💾 Save Expense')
            self.widget(first, 'text_input', 'Income Source').set_value('Session one income')
            self.widget(first, 'number_input', 'Received Amount (LKR)').set_value(1234)
            self.click(first, 'Save Income')

            refreshed = self.app()
            saved_snapshot = None
            second = self.app()
            for session, expenses, incomes in [
                (refreshed, ['Session one expense'], ['Session one income']),
                (second, [], []),
            ]:
                session.run()
                self.assertHealthy(session)
                path = Path(session.session_state['database_directory'].name) / 'expenses.db'
                with patch.object(db, 'DB_PATH', path):
                    self.assertEqual([row['description'] for row in db.get_expenses()], expenses)
                    self.assertEqual([row['source'] for row in db.get_incomes()], incomes)
            self.assertNotEqual(
                refreshed.session_state['database_directory'].name,
                second.session_state['database_directory'].name,
            )

    def test_app_without_monthly_plans(self):
        for scenario in ['expenses', 'incomes']:
            with self.subTest(scenario=scenario):
                if scenario == 'expenses':
                    db.add_expense('2026-10-01', 'Lunch', 'Food', 100)
                else:
                    db.add_income('2026-11-01', 'Work', 'Salary', 1000)
                self.app()

    def test_plan_only_app(self):
        db.save_monthly_plan('2026-10', 0, 500)
        self.app()

    def test_expense_flow(self):
        at = self.app()
        self.click(at, '💾 Save Expense')
        self.assertEqual(db.get_expenses(), [])
        self.assertTrue(any('Description' in e.value for e in at.error))
        at.text_input(key='new_expense_description').set_value('pizza for dinner').run()
        self.click(at, '✨ Suggest Category with AI')
        self.assertEqual(at.selectbox(key='new_expense_category').value, 'Food')
        at.text_input(key='new_expense_description').set_value('!!! ???').run()
        self.click(at, '✨ Suggest Category with AI')
        self.assertEqual(at.selectbox(key='new_expense_category').value, 'Food')
        self.assertTrue(any('No category match found' in w.value for w in at.warning))
        at.text_input(key='new_expense_description').set_value('pizza for dinner').run()
        at.number_input(key='new_expense_amount').set_value(500)
        self.click(at, '💾 Save Expense')
        self.assertEqual(db.get_expenses()[0]['amount'], 500)
        self.assertEqual(at.text_input(key='new_expense_description').value, '')
        self.assertIsNone(at.number_input(key='new_expense_amount').value)
        self.assertEqual(at.selectbox(key='new_expense_category').value, 'Other')
        self.widget(at, 'text_input', 'Description').set_value('Updated lunch')
        self.widget(at, 'number_input', 'Amount').set_value(600)
        self.click(at, 'Update Expense')
        self.assertEqual(db.get_expenses()[0]['description'], 'Updated lunch')
        self.assertEqual(db.get_expenses()[0]['amount'], 600)
        self.click(at, 'Delete Expense')
        self.assertEqual(len(db.get_expenses()), 1)
        self.widget(at, 'checkbox', 'Confirm deletion').check()
        self.click(at, 'Delete Expense')
        self.assertEqual(db.get_expenses(), [])

    def test_filters(self):
        db.add_expense('2026-09-01', 'Bus ride', 'Transport', 200)
        db.add_expense('2026-10-01', 'Lunch [special]', 'Food', 500)
        at = self.app()
        self.widget(at, 'selectbox', 'Select Month').select('2026-10').run()
        self.assertHealthy(at)
        self.assertEqual(at.tabs[2].dataframe[0].value['description'].tolist(), ['Lunch [special]'])
        self.widget(at, 'text_input', 'Search Transactions').set_value('[special]').run()
        self.assertHealthy(at)
        self.assertEqual(len(at.tabs[2].dataframe[0].value), 1)
        self.widget(at, 'multiselect', 'Select Categories').set_value([]).run()
        self.assertHealthy(at)
        self.assertTrue(at.tabs[2].dataframe[0].value.empty)

    def test_income_flow(self):
        at = self.app()
        self.click(at, 'Save Income')
        self.assertEqual(db.get_incomes(), [])
        self.widget(at, 'text_input', 'Income Source').set_value('Project')
        self.widget(at, 'number_input', 'Received Amount (LKR)').set_value(1000)
        self.click(at, 'Save Income')
        self.assertEqual(db.get_incomes()[0]['amount'], 1000)
        self.assertEqual(at.text_input(key='new_income_source').value, '')
        self.assertIsNone(at.number_input(key='new_income_amount').value)
        self.widget(at, 'text_input', 'Income Source', 1).set_value('New project')
        self.widget(at, 'number_input', 'Amount (LKR)', 1).set_value(2000)
        self.click(at, 'Update Income')
        self.assertEqual(db.get_incomes()[0]['source'], 'New project')
        self.assertEqual(db.get_incomes()[0]['amount'], 2000)
        self.click(at, 'Delete Income')
        self.assertEqual(len(db.get_incomes()), 1)
        self.widget(at, 'checkbox', 'Confirm permanent deletion').check()
        self.click(at, 'Delete Income')
        self.assertEqual(db.get_incomes(), [])

    def test_budget_and_plan_flow(self):
        at = self.app()
        self.widget(at, 'number_input', 'Monthly Budget (LKR)').set_value(500)
        self.click(at, 'Save Budget')
        month = date.today().strftime('%Y-%m')
        self.assertEqual(db.get_budget(month), 500)
        self.widget(at, 'number_input', 'Expected Income (LKR)').set_value(2000)
        self.widget(at, 'number_input', 'Expected Expenses (LKR)').set_value(700)
        self.click(at, 'Save Monthly Plan')
        self.assertEqual(db.get_monthly_plans()[0]['expected_income'], 2000)
        self.assertEqual(db.get_monthly_plans()[0]['expected_expenses'], 700)
        db.add_expense(date.today(), 'Rent', 'Bills', 1000)
        at.run()
        self.assertHealthy(at)
        self.assertTrue(any('budget exceeded' in e.value for e in at.error))

    def test_switch_records_preserves_correct_values(self):
        db.add_expense('2026-10-01', 'One', 'Food', 100)
        db.add_expense('2026-10-02', 'Two', 'Food', 100)
        at = self.app()
        self.widget(at, 'text_input', 'Description').set_value('Unsubmitted edit').run()
        self.widget(at, 'selectbox', 'Select Transaction').select(1).run()
        self.assertHealthy(at)
        self.assertEqual(self.widget(at, 'text_input', 'Description').value, 'One')
        self.assertEqual(self.widget(at, 'number_input', 'Amount').value, 100)

    def test_legacy_category(self):
        db.add_expense('2026-10-01', 'Old entry', 'Legacy category', 100)
        at = self.app()
        self.assertEqual(self.widget(at, 'selectbox', 'Category').value, 'Legacy category')

    def test_category_model(self):
        self.assertEqual(predict_category(''), (None, 0.0))
        for text, expected in [
            ('pizza for dinner', 'Food'),
            ('bus ticket', 'Transport'),
            ('electricity bill', 'Bills'),
            ('railway season ticket', 'Transport'),
            ('Udemy Python', 'Education'),
            ('CEB payment', 'Bills'),
            ('medical lab charges', 'Health'),
        ]:
            with self.subTest(text=text):
                category, score = predict_category(text)
                self.assertEqual(category, expected)
                self.assertTrue(0 <= score <= 1)

    def test_anomaly_detection(self):
        empty = detect_unusual_expenses(pd.DataFrame(columns=['amount', 'category']))
        self.assertTrue(empty.empty)
        amounts = [100] * 59 + [10000]
        data = pd.DataFrame({'category': ['Food'] * 60, 'amount': amounts})
        result = detect_unusual_expenses(data)
        self.assertTrue(result.iloc[-1]['is_unusual'])
        self.assertEqual(result['is_unusual'].sum(), 1)
        self.assertNotIn('is_unusual', data.columns)


    def test_income_shortcut_and_navigation_after_save(self):
        at = self.app()
        self.click(at, 'Add Income')
        self.assertEqual(at.session_state['main_tabs'], '💰 Income & Planning')
        self.assertEqual(at.session_state['finance_tabs'], '➕ Add Income')
        self.widget(at, 'text_input', 'Income Source').set_value('Job')
        self.widget(at, 'number_input', 'Received Amount (LKR)').set_value(9000)
        self.click(at, 'Save Income')
        self.assertEqual(at.session_state['main_tabs'], '💰 Income & Planning')
        self.assertEqual(at.session_state['finance_tabs'], '➕ Add Income')
        self.assertEqual(db.get_incomes()[0]['amount'], 9000)
        self.assertEqual(self.widget(at, 'text_input', 'Income Source').value, '')

    def test_expectations_shortcut_and_live_preview(self):
        at = self.app()
        self.click(at, 'Set Expectations')
        self.assertEqual(at.session_state['finance_tabs'], '🎯 Set Expectations')
        self.widget(at, 'number_input', 'Expected Income (LKR)').set_value(8000).run()
        self.widget(at, 'number_input', 'Expected Expenses (LKR)').set_value(3000).run()
        self.assertHealthy(at)
        preview = [m.value for m in at.metric if m.label == 'Expected Net Savings']
        self.assertEqual(preview, ['LKR 5,000'])
        self.click(at, 'Save Monthly Plan')
        self.assertEqual(at.session_state['finance_tabs'], '🎯 Set Expectations')
        self.assertEqual(db.get_monthly_plans()[0]['expected_expenses'], 3000)
        self.assertEqual(len(db.get_monthly_plans()), 1)
        self.widget(at, 'number_input', 'Expected Expenses (LKR)').set_value(2000).run()
        self.click(at, 'Save Monthly Plan')
        self.assertEqual(db.get_monthly_plans()[0]['expected_expenses'], 2000)
        self.assertEqual(len(db.get_monthly_plans()), 1)

    def test_filters_limit_editable_transactions(self):
        db.add_expense('2026-09-01', 'Bus', 'Transport', 100)
        db.add_expense('2026-10-01', 'Lunch', 'Food', 300)
        at = self.app()
        self.widget(at, 'selectbox', 'Select Month').select('2026-09').run()
        self.assertEqual(self.widget(at, 'selectbox', 'Select Transaction').options, ['#1 - Bus'])
        self.widget(at, 'text_input', 'Search Transactions').set_value('not found').run()
        self.assertFalse(any(w.label == 'Select Transaction' for w in at.selectbox))

    def test_legacy_expense_remains_visible_and_unchanged(self):
        db.add_expense('2026-10-01', 'Old', 'Legacy', 100)
        at = self.app()
        self.assertEqual(len(at.tabs[2].dataframe[0].value), 1)
        self.click(at, 'Update Expense')
        self.assertEqual(db.get_expenses()[0]['category'], 'Legacy')

    def test_legacy_income_category_preserved(self):
        db.add_income('2026-10-01', 'Old income', 'Legacy', 100)
        at = self.app()
        self.click(at, 'Update Income')
        self.assertEqual(db.get_incomes()[0]['category'], 'Legacy')

    def test_database_rejects_invalid_inputs(self):
        invalid_transactions = [
            ('not-a-date', 'Lunch', 'Food', 100),
            ('2026-02-30', 'Lunch', 'Food', 100),
            ('2026-10-01', '   ', 'Food', 100),
            ('2026-10-01', 'Lunch', '', 100),
            ('2026-10-01', 'Lunch', 'Food', 1.5),
            ('2026-10-01', 'Lunch', 'Food', 0),
            ('2026-10-01', 'Lunch', 'Food', -1),
            ('2026-10-01', 'Lunch', 'Food', float('inf')),
            ('2026-10-01', 'Lunch', 'Food', 2**63),
        ]
        for function in [db.add_expense, db.add_income]:
            for args in invalid_transactions:
                with self.subTest(function=function.__name__, args=args):
                    with self.assertRaises(ValueError):
                        function(*args)
        self.assertEqual(db.get_expenses(), [])
        self.assertEqual(db.get_incomes(), [])
        for month in ['2026-13', '2026-1', '2026-10-01', 'x']:
            with self.subTest(month=month):
                with self.assertRaises(ValueError):
                    db.set_budget(month, 100)
                with self.assertRaises(ValueError):
                    db.save_monthly_plan(month, 100, 0)
        with self.assertRaises(ValueError):
            db.save_monthly_plan('2026-10', -1, 0)

    def test_anomalies_with_duplicate_indices_and_bad_amounts(self):
        values = [100] * 59 + [10000, float('inf'), 'oops', 0, -1]
        data = pd.DataFrame({'amount': values, 'category': ['Food'] * len(values)}, index=[0] * len(values))
        result = detect_unusual_expenses(data)
        self.assertEqual(result.index.tolist(), data.index.tolist())
        self.assertTrue(result.iloc[59]['is_unusual'])
        self.assertFalse(result.iloc[60:]['is_unusual'].any())

    def test_unknown_description_returns_other(self):
        category, score = predict_category('!!! ???')
        self.assertEqual((category, score), ('Other', 0.0))


    def test_csv_exports_match_records_and_filters(self):
        import io
        import streamlit as st
        db.add_expense('2026-09-01', 'Bus', 'Transport', 100)
        db.add_expense('2026-10-01', 'Lunch, special', 'Food', 300)
        db.add_income('2026-10-01', 'Work', 'Salary', 2000)
        db.save_monthly_plan('2026-10', 2500, 800)
        forecast_at_fixed_date = partial(forecast_finances, today=date(2026, 11, 1))
        with (
            patch('finance.forecast_finances', forecast_at_fixed_date),
            patch.object(st, 'download_button', wraps=st.download_button) as download,
        ):
            at = self.app()
            exports = {call.args[0]: pd.read_csv(io.BytesIO(call.kwargs['data'])) for call in download.call_args_list}
            self.assertEqual(set(exports), {
                '📥 Download CSV', '📥 Export Income CSV',
                '📥 Download Financial Report', '📥 Download Forecast CSV',
            })
            forecast = exports['📥 Download Forecast CSV']
            self.assertEqual(forecast['Month'].tolist(), ['2026-11', '2026-12'])
            pd.testing.assert_series_equal(
                forecast['Forecast Net'],
                forecast['Forecast Income'] - forecast['Forecast Expenses'],
                check_names=False,
            )
            self.assertEqual(exports['📥 Download CSV']['description'].tolist(), ['Lunch, special', 'Bus'])
            self.assertEqual(exports['📥 Export Income CSV']['amount'].tolist(), [2000])
            report = exports['📥 Download Financial Report'].set_index('Month')
            self.assertEqual(report.loc['2026-10', 'Actual Net'], 1700)
            self.assertEqual(report.loc['2026-10', 'Expected Net'], 1700)
            download.reset_mock()
            self.widget(at, 'selectbox', 'Select Month').select('2026-09').run()
            self.assertHealthy(at)
            filtered = [c for c in download.call_args_list if c.args[0] == '📥 Download CSV'][-1]
            self.assertEqual(pd.read_csv(io.BytesIO(filtered.kwargs['data']))['description'].tolist(), ['Bus'])

    def test_switch_planning_month_and_budget_month(self):
        db.save_monthly_plan('2026-09', 5000, 2000)
        db.save_monthly_plan('2026-10', 9000, 4000)
        db.set_budget('2026-09', 600)
        db.set_budget('2026-10', 900)
        at = self.app()
        for month, income, expenses, budget in [(9, 5000, 2000, 600), (10, 9000, 4000, 900)]:
            self.widget(at, 'date_input', 'Select Planning Month').set_value(date(2026, month, 1)).run()
            self.assertHealthy(at)
            self.assertEqual(self.widget(at, 'number_input', 'Expected Income (LKR)').value, income)
            self.assertEqual(self.widget(at, 'number_input', 'Expected Expenses (LKR)').value, expenses)
            self.widget(at, 'date_input', 'Budget Month').set_value(date(2026, month, 1)).run()
            self.assertHealthy(at)
            self.assertEqual(self.widget(at, 'number_input', 'Monthly Budget (LKR)').value, budget)

    def test_exact_budget_and_low_history(self):
        db.set_budget(date.today().strftime('%Y-%m'), 100)
        db.add_expense(date.today(), 'Food', 'Food', 100)
        at = self.app()
        self.assertFalse(any('budget exceeded' in e.value for e in at.error))
        self.assertTrue(any('full monthly budget' in w.value for w in at.warning))
        result = detect_unusual_expenses(pd.DataFrame({'category': ['Food'] * 7, 'amount': [100] * 6 + [10000]}))
        self.assertFalse(result['is_unusual'].any())

    def test_invalid_updates_leave_saved_records_unchanged(self):
        db.add_expense('2026-10-01', 'Original', 'Food', 100)
        db.add_income('2026-10-01', 'Original', 'Salary', 100)
        for function in [db.update_expense, db.update_income]:
            with self.assertRaises(ValueError):
                function(1, 'bad date', 'Changed', 'Food', 200)
            with self.assertRaises(ValueError):
                function(1, '2026-10-01', 'Changed', 'Food', 1.5)
        self.assertEqual(db.get_expenses()[0]['description'], 'Original')
        self.assertEqual(db.get_incomes()[0]['source'], 'Original')


if __name__ == '__main__':
    unittest.main(verbosity=2)
